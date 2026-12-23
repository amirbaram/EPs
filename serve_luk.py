#!/usr/bin/env python3
"""serve_luk.py — Martin Luk 5-Layer Stock Selection & Watchlist Studio (Port 8792).

Interactive dashboard to visualize and manage Martin Luk's systematic watchlists:
  1. Top-Down Market Regime Breadth Meter (Lead vs. Lag Ratio & Trade Permissions).
  2. The 5 Watchlists:
     - 🎯 Stocks to Consider Long (AVWAP Handshake & 9/21 EMA Pullback Coils)
     - 🎯 Stocks to Consider Short (Weak Bounce into Declining Resistance & Climaxes)
     - ⚡ Potent Watchlist (Daily Prior-Session Explosive Movers)
     - 🏆 Weekly Performance Leaders (30D & 90D Secular RS Leaders)
     - 👑 Leading Bucket (9 > 21 > 50 EMA Stack)
     - ⚖️ Mediocre Bucket (Tangled / Base-building)
     - 🔻 Lagging Bucket (9 < 21 < 50 EMA Stack)
  3. Interactive Candlestick Chart with 9, 21, 50, 150 EMAs, Anchored VWAP, Trigger, & Stop lines.
  4. 1-Click Copy & Download for TradingView.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request, send_file

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_luk_watchlists
import datastore
import hvc_screener
import labels
import tv_export
from luk import martin_luk_engine as luk_eng

labels.load()

PORT = int(os.environ.get("PORT", 8792))
WATCHLIST_DIR = ROOT / "data" / "watchlists"
WATCHLIST_DIR.mkdir(parents=True, exist_ok=True)
ET_TZ = ZoneInfo("America/New_York")
INTRADAY_SNAPSHOT_FILE = WATCHLIST_DIR / "luk_intraday_snapshot.json"
INTRADAY_COOLDOWN_S = 60

_INTRADAY_LOCK = threading.Lock()
_INTRADAY_STATE: Dict[str, Any] = {
    "epoch": 0,
    "bars": {},
    "fetched_at_ts": 0.0,
    "fetched_at_et": "",
    "requested_count": 0,
    "fetched_count": 0,
    "scope": "none",
    "bar_date": "",
}
_ROW_EVAL_CACHE: Dict[Tuple[str, int], Tuple[int, Optional[dict]]] = {}
_LATEST_MARKET_DATE_CACHE: Tuple[int, str, float] = (0, "", 0.0)

app = Flask(__name__)


def _bar_file_mtime_ns(clean_sym: str) -> int:
    """Return mtime_ns of the local datastore file for `clean_sym` (0 if missing)."""
    try:
        p = datastore.bar_path(clean_sym)
        if not p.exists() and "." in clean_sym:
            alt = datastore.bar_path(clean_sym.replace(".", "-"))
            if alt.exists():
                p = alt
        return int(p.stat().st_mtime_ns) if p.exists() else 0
    except OSError:
        return 0


def _latest_datastore_market_date() -> Tuple[str, float]:
    """Return `(latest_date, mtime_s)` from SPY's local datastore bar file."""
    global _LATEST_MARKET_DATE_CACHE
    try:
        p = datastore.bar_path("SPY")
        if not p.exists():
            return "", 0.0
        st = p.stat()
        mtime_ns = int(st.st_mtime_ns)
        mtime_s = float(st.st_mtime)
    except OSError:
        return "", 0.0

    cached_ns, cached_dt, cached_s = _LATEST_MARKET_DATE_CACHE
    if mtime_ns == cached_ns and cached_dt:
        return cached_dt, cached_s

    df = datastore.load_bars("SPY")
    if df is None or df.empty:
        return "", 0.0
    last_dt = str(df.index[-1])[:10]
    _LATEST_MARKET_DATE_CACHE = (mtime_ns, last_dt, mtime_s)
    return last_dt, mtime_s


def _reset_intraday_state_locked() -> None:
    """Reset in-memory intraday state and row eval cache; caller must hold `_INTRADAY_LOCK`."""
    _INTRADAY_STATE["epoch"] = int(_INTRADAY_STATE["epoch"]) + 1
    _INTRADAY_STATE["bars"] = {}
    _INTRADAY_STATE["fetched_at_ts"] = 0.0
    _INTRADAY_STATE["fetched_at_et"] = ""
    _INTRADAY_STATE["requested_count"] = 0
    _INTRADAY_STATE["fetched_count"] = 0
    _INTRADAY_STATE["scope"] = "none"
    _INTRADAY_STATE["bar_date"] = ""
    _ROW_EVAL_CACHE.clear()


def _unlink_intraday_snapshot_file() -> None:
    """Remove persisted intraday snapshot file if present."""
    try:
        if INTRADAY_SNAPSHOT_FILE.exists():
            INTRADAY_SNAPSHOT_FILE.unlink()
    except OSError:
        pass


def _clear_intraday_state(remove_file: bool = True) -> None:
    """Reset in-memory intraday snapshot state, clear row cache, and optionally unlink snapshot file."""
    with _INTRADAY_LOCK:
        _reset_intraday_state_locked()
    if remove_file:
        _unlink_intraday_snapshot_file()


def _is_intraday_snapshot_stale(bar_date: str, fetched_at_ts: float) -> bool:
    """True when snapshot is older than 24h or superseded by newer local EOD datastore bars."""
    if fetched_at_ts <= 0.0 or (time.time() - fetched_at_ts) >= 86400:
        return True
    latest_mkt_date, latest_mkt_mtime_s = _latest_datastore_market_date()
    if latest_mkt_date and bar_date:
        if latest_mkt_date > bar_date:
            return True
        if latest_mkt_date == bar_date and latest_mkt_mtime_s > fetched_at_ts:
            return True
    return False


def _expire_stale_intraday_if_needed() -> bool:
    """Clear in-memory & persisted intraday state if superseded by EOD datastore or >24h old."""
    with _INTRADAY_LOCK:
        has_bars = bool(_INTRADAY_STATE["bars"])
        bar_date = str(_INTRADAY_STATE["bar_date"] or "")
        fetched_at_ts = float(_INTRADAY_STATE["fetched_at_ts"] or 0.0)
    if not has_bars or not _is_intraday_snapshot_stale(bar_date, fetched_at_ts):
        return False

    expired = False
    with _INTRADAY_LOCK:
        if (
            bool(_INTRADAY_STATE["bars"])
            and str(_INTRADAY_STATE["bar_date"] or "") == bar_date
            and float(_INTRADAY_STATE["fetched_at_ts"] or 0.0) == fetched_at_ts
        ):
            _reset_intraday_state_locked()
            expired = True
    if expired:
        _unlink_intraday_snapshot_file()
    return expired


def _load_persisted_intraday_snapshot() -> None:
    """Restore recent intraday snapshot from disk if still valid and not superseded by EOD."""
    if not INTRADAY_SNAPSHOT_FILE.exists():
        return
    try:
        data = json.loads(INTRADAY_SNAPSHOT_FILE.read_text())
        if not isinstance(data, dict):
            return
        ts = float(data.get("fetched_at_ts", 0.0) or 0.0)
        bars = data.get("bars") or {}
        bar_date = str(data.get("bar_date", "") or "")
        if isinstance(bars, dict) and bars and not _is_intraday_snapshot_stale(bar_date, ts):
            _INTRADAY_STATE.update({
                "epoch": 1,
                "bars": bars,
                "fetched_at_ts": ts,
                "fetched_at_et": str(data.get("fetched_at_et", "")),
                "requested_count": int(data.get("requested_count", len(bars))),
                "fetched_count": int(data.get("fetched_count", len(bars))),
                "scope": str(data.get("scope", "cached")),
                "bar_date": bar_date,
            })
        else:
            try:
                INTRADAY_SNAPSHOT_FILE.unlink()
            except OSError:
                pass
    except Exception:
        pass


_load_persisted_intraday_snapshot()


def _intraday_status_payload() -> Dict[str, Any]:
    _expire_stale_intraday_if_needed()
    with _INTRADAY_LOCK:
        bars = _INTRADAY_STATE["bars"]
        ts = float(_INTRADAY_STATE["fetched_at_ts"] or 0.0)
        age_s = round(max(0.0, time.time() - ts), 1) if ts > 0 else None
        now_et = dt.datetime.now(ET_TZ)
        mins = now_et.hour * 60 + now_et.minute
        is_mkt = (now_et.weekday() < 5) and (9 * 60 + 30 <= mins < 16 * 60)
        return {
            "active": bool(bars),
            "fetched_count": len(bars),
            "requested_count": int(_INTRADAY_STATE["requested_count"]),
            "fetched_at_et": _INTRADAY_STATE["fetched_at_et"],
            "bar_date": _INTRADAY_STATE["bar_date"],
            "scope": _INTRADAY_STATE["scope"],
            "age_s": age_s,
            "cooldown_s": INTRADAY_COOLDOWN_S,
            "is_market_hours": is_mkt,
            "epoch": int(_INTRADAY_STATE["epoch"]),
        }


def _read_watchlist_symbols(category: str, scope: str = "curated") -> List[str]:
    """Read deduplicated symbols from one or more Luk watchlist `.txt` files."""
    cat_clean = category.strip().lower()
    fname_map = {
        "consider_long": "luk_consider_long.txt",
        "consider_short": "luk_consider_short.txt",
        "potent": "luk_potent.txt",
        "weekly_leaders": "luk_weekly_leaders.txt",
        "leading": "luk_leading.txt",
        "mediocre": "luk_mediocre.txt",
        "lagging": "luk_lagging.txt",
    }

    if cat_clean in ("strong_rvol", "all_buckets"):
        target_cats = ("leading", "mediocre", "lagging")
    else:
        target_cats = (cat_clean,)

    symbols: List[str] = []
    seen: set[str] = set()
    for c_key in target_cats:
        if scope == "all" and c_key in ("consider_long", "consider_short", "leading", "mediocre", "lagging"):
            filename = f"luk_all_{c_key}.txt"
        else:
            filename = fname_map.get(c_key, "luk_consider_long.txt")
        path = WATCHLIST_DIR / filename
        if not path.exists():
            get_summary_data()
        if path.exists():
            with open(path, "r") as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith("#"):
                        su = s.upper()
                        ds = tv_export.to_datastore_symbol(su)
                        if ds and ds not in seen:
                            seen.add(ds)
                            symbols.append(su)
    return symbols


def _fetch_intraday_for_symbols(symbols: List[str], scope_label: str = "all_buckets", force: bool = False) -> Dict[str, Any]:
    """Fetch batched 1d intraday bars from yfinance for the given symbols with cooldown protection."""
    yf_to_ds: Dict[str, str] = {}
    for raw_s in symbols:
        ds_sym = tv_export.to_datastore_symbol(raw_s)
        if not ds_sym:
            continue
        yf_sym = ds_sym.replace(".", "-")
        yf_to_ds[yf_sym] = ds_sym

    with _INTRADAY_LOCK:
        ts = float(_INTRADAY_STATE["fetched_at_ts"] or 0.0)
        cached_bars = _INTRADAY_STATE["bars"]
        missing_yf = [yf_s for yf_s, ds_s in yf_to_ds.items() if ds_s not in cached_bars]
        if not force and ts > 0 and cached_bars:
            elapsed_since = time.time() - ts
            if elapsed_since < INTRADAY_COOLDOWN_S:
                if not missing_yf:
                    status = {
                        "status": "ok",
                        "cooldown_hit": True,
                        "retry_after_s": round(INTRADAY_COOLDOWN_S - elapsed_since, 1),
                        "elapsed_s": 0.0,
                    }
                    status.update({
                        "fetched_count": len(cached_bars),
                        "requested_count": len(yf_to_ds),
                        "fetched_at_et": _INTRADAY_STATE["fetched_at_et"],
                        "bar_date": _INTRADAY_STATE["bar_date"],
                        "scope": _INTRADAY_STATE["scope"],
                    })
                    return status
                yf_list = missing_yf
            else:
                yf_list = list(yf_to_ds.keys())
        else:
            yf_list = list(yf_to_ds.keys())

    t0 = time.time()
    frames = hvc_screener._download_yf_batches(
        yf_list,
        period="5d",
        interval="1d",
        batch_size=100,
        prepost=False,
    ) if yf_list else {}

    now_et = dt.datetime.now(ET_TZ)
    fetched_et_str = now_et.strftime("%Y-%m-%d %H:%M ET")
    new_bars: Dict[str, Dict[str, Any]] = {}
    latest_bar_date = ""

    for yf_sym, sub in frames.items():
        ds_sym = yf_to_ds.get(yf_sym, yf_sym)
        if sub is None or sub.empty:
            continue
        sub = sub.sort_index().dropna(subset=["close"])
        if sub.empty:
            continue
        last_row = sub.iloc[-1]
        c = float(last_row.get("close", 0.0) or 0.0)
        if not math.isfinite(c) or c <= 0.0:
            continue
        o = float(last_row.get("open", c) or c)
        h = float(last_row.get("high", max(o, c)) or max(o, c))
        l = float(last_row.get("low", min(o, c)) or min(o, c))
        v = float(last_row.get("volume", 0.0) or 0.0)
        bar_date = str(sub.index[-1])[:10]
        if bar_date > latest_bar_date:
            latest_bar_date = bar_date
        prev_close = float(sub.iloc[-2]["close"]) if len(sub) >= 2 else None
        bar_et = sub.attrs.get("fetched_at_et")
        bar_et_iso = bar_et.isoformat() if isinstance(bar_et, dt.datetime) else now_et.replace(tzinfo=None).isoformat()
        new_bars[ds_sym] = {
            "date": bar_date,
            "open": round(o, 4),
            "high": round(h, 4),
            "low": round(l, 4),
            "close": round(c, 4),
            "volume": int(max(0.0, v)),
            "prev_close": round(prev_close, 4) if (prev_close and math.isfinite(prev_close)) else None,
            "fetched_at_et_iso": bar_et_iso,
        }

    elapsed_s = round(time.time() - t0, 2)
    with _INTRADAY_LOCK:
        # Merge into existing bars if same bar_date so bucket-by-bucket pulls accumulate
        if latest_bar_date and _INTRADAY_STATE["bar_date"] == latest_bar_date:
            merged_bars = dict(_INTRADAY_STATE["bars"])
            merged_bars.update(new_bars)
        else:
            merged_bars = new_bars
        _INTRADAY_STATE["epoch"] = int(_INTRADAY_STATE["epoch"]) + 1
        _INTRADAY_STATE["bars"] = merged_bars
        _INTRADAY_STATE["fetched_at_ts"] = time.time()
        _INTRADAY_STATE["fetched_at_et"] = fetched_et_str
        _INTRADAY_STATE["requested_count"] = len(yf_to_ds)
        _INTRADAY_STATE["fetched_count"] = len(merged_bars)
        _INTRADAY_STATE["scope"] = scope_label
        _INTRADAY_STATE["bar_date"] = latest_bar_date or _INTRADAY_STATE["bar_date"]
        _ROW_EVAL_CACHE.clear()

        try:
            with open(INTRADAY_SNAPSHOT_FILE, "w") as f:
                json.dump(_sanitize_json({
                    "bars": merged_bars,
                    "fetched_at_ts": _INTRADAY_STATE["fetched_at_ts"],
                    "fetched_at_et": fetched_et_str,
                    "requested_count": len(yf_to_ds),
                    "fetched_count": len(merged_bars),
                    "scope": scope_label,
                    "bar_date": _INTRADAY_STATE["bar_date"],
                }), f)
        except Exception:
            pass

    return {
        "status": "ok",
        "cooldown_hit": False,
        "retry_after_s": 0.0,
        "elapsed_s": elapsed_s,
        "fetched_count": len(new_bars),
        "total_cached": len(_INTRADAY_STATE["bars"]),
        "requested_count": len(yf_to_ds),
        "fetched_at_et": fetched_et_str,
        "bar_date": _INTRADAY_STATE["bar_date"],
        "scope": scope_label,
    }


def _load_symbol_bars_with_intraday(sym: str, use_intraday: bool = True) -> Tuple[str, Optional[pd.DataFrame], bool, Optional[dt.datetime], str]:
    """Load datastore bars and optionally overlay cached intraday quote."""
    clean_sym = tv_export.to_datastore_symbol(sym)
    df = datastore.load_bars(clean_sym)
    if df is None and "." in clean_sym:
        hyphen_sym = clean_sym.replace(".", "-")
        df = datastore.load_bars(hyphen_sym)
        if df is not None:
            clean_sym = hyphen_sym
    if df is None or len(df) < 20:
        return clean_sym, None, False, None, ""

    is_live = False
    bar_et: Optional[dt.datetime] = None
    intraday_time_et = ""
    if use_intraday:
        with _INTRADAY_LOCK:
            live_bar = _INTRADAY_STATE["bars"].get(clean_sym)
            snap_time_et = str(_INTRADAY_STATE["fetched_at_et"] or "")
            snap_ts = float(_INTRADAY_STATE["fetched_at_ts"] or 0.0)
        if live_bar:
            last_local_dt = str(df.index[-1])[:10]
            live_dt = str(live_bar.get("date", "") or "")[:10]
            local_mtime_s = _bar_file_mtime_ns(clean_sym) / 1e9
            should_apply = bool(live_dt) and (
                live_dt > last_local_dt
                or (live_dt == last_local_dt and (local_mtime_s == 0.0 or snap_ts >= local_mtime_s))
            )
            if should_apply:
                df = luk_eng.apply_intraday_bar(df, live_bar)
                is_live = True
                intraday_time_et = snap_time_et
                iso_str = live_bar.get("fetched_at_et_iso")
                if iso_str:
                    try:
                        bar_et = dt.datetime.fromisoformat(str(iso_str))
                    except Exception:
                        bar_et = None
                if bar_et is None:
                    bar_et = dt.datetime.now(ET_TZ).replace(tzinfo=None)

    return clean_sym, df, is_live, bar_et, intraday_time_et


def _evaluate_symbol_live(sym: str, use_intraday: bool = True) -> Optional[dict]:
    """Evaluate a symbol with optional intraday overlay, MA/Gap proximity, and HVC-style RVOL."""
    if use_intraday:
        _expire_stale_intraday_if_needed()
    clean_sym = tv_export.to_datastore_symbol(sym)
    with _INTRADAY_LOCK:
        epoch = int(_INTRADAY_STATE["epoch"]) if (use_intraday and _INTRADAY_STATE["bars"]) else -1
    mtime_ns = _bar_file_mtime_ns(clean_sym)
    cache_key = (clean_sym, epoch)
    cached = _ROW_EVAL_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime_ns and (mtime_ns > 0 or cached[1] is None):
        return cached[1]

    clean_sym, df, is_live, bar_et, intraday_time_et = _load_symbol_bars_with_intraday(clean_sym, use_intraday=use_intraday)
    mtime_ns = _bar_file_mtime_ns(clean_sym)
    if df is None or len(df) < 50:
        _ROW_EVAL_CACHE[cache_key] = (mtime_ns, None)
        return None

    ind_df = luk_eng.compute_indicators(df)
    if ind_df.empty:
        _ROW_EVAL_CACHE[cache_key] = (mtime_ns, None)
        return None

    last = ind_df.iloc[-1]
    c = float(last["close"])
    if c < 5.0:
        _ROW_EVAL_CACHE[cache_key] = (mtime_ns, None)
        return None

    day_dv = float(last.get("dollar_volume", 0.0) or 0.0)
    med_dv = float(last.get("med_dollar_vol20", 0.0) or 0.0)
    bucket = luk_eng.classify_bucket(last)
    is_potent = luk_eng.check_potent_scan(last, min_dollar_vol=100_000_000.0)
    is_weekly_leader = luk_eng.check_weekly_leader_scan(last, min_dollar_vol=100_000_000.0)
    long_setup = luk_eng.evaluate_consider_long(ind_df)
    short_setup = luk_eng.evaluate_consider_short(ind_df)

    prox = luk_eng.compute_ma_and_gap_proximity(ind_df, max_atr_dist=0.10)
    prox_lean = {**prox, "active_gaps": prox["active_gaps"][:4]}
    vol_profiles = hvc_screener._load_intraday_vol_profiles()
    is_live_projection = bool(is_live and bar_et is not None and str(df.index[-1])[:10] == bar_et.strftime("%Y-%m-%d"))
    rvol_info = luk_eng.compute_hvc_style_rvol(
        df,
        now_et=bar_et,
        stock_curve=vol_profiles.get(clean_sym),
        is_intraday=is_live_projection,
    )
    h1_df = None
    try:
        from live_charts.pine_indicators import _load_1h_df
        h1_df = _load_1h_df(clean_sym)
    except Exception:
        h1_df = None
    mc = luk_eng.compute_luk_masterclass_metrics(df, df_1h=h1_df, symbol=clean_sym)

    sector = labels.sector(clean_sym) or "Unassigned"
    themes_list = labels.themes(clean_sym) or []
    theme = ", ".join(themes_list[:2]) if themes_list else ""
    full_symbol = tv_export.format_tv_symbol(clean_sym)
    exch = full_symbol.split(":")[0] if ":" in full_symbol else ""

    row = {
        "symbol": clean_sym,
        "full_symbol": full_symbol,
        "exchange": exch,
        "bar_date": str(df.index[-1])[:10],
        "close": round(c, 2),
        "pct_change": round(float(last.get("pct_change", 0.0) or 0.0), 2),
        "atr_pct": round(float(last.get("atr_pct", 0.0) or 0.0), 2),
        "atr14": round(float(last.get("atr14", 0.0) or 0.0), 2),
        "dollar_vol_m": round(max(day_dv, med_dv) / 1_000_000.0, 1),
        "roc30": round(float(last.get("roc30", 0.0) or 0.0), 1),
        "roc90": round(float(last.get("roc90", 0.0) or 0.0), 1),
        "bucket": bucket,
        "sector": sector,
        "theme": theme,
        "is_potent": is_potent,
        "is_weekly_leader": is_weekly_leader,
        "long_setup": long_setup,
        "short_setup": short_setup,
        "is_intraday": is_live,
        "intraday_time_et": intraday_time_et,
        **rvol_info,
        **mc,
        **prox_lean,
    }
    if mtime_ns > 0:
        _ROW_EVAL_CACHE[cache_key] = (mtime_ns, row)
    return row


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        return None if (math.isnan(obj) or math.isinf(obj)) else float(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


@app.after_request
def add_cors_headers(response: Response) -> Response:
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


def get_summary_data() -> dict:
    """Read luk_summary.json, or generate if missing."""
    p = WATCHLIST_DIR / "luk_summary.json"
    if not p.exists():
        return build_luk_watchlists.run_luk_pipeline(max_symbols=500)
    try:
        with open(p, "r") as f:
            return json.load(f)
    except Exception:
        return build_luk_watchlists.run_luk_pipeline(max_symbols=500)


@app.route("/api/summary")
def api_summary():
    return jsonify(_sanitize_json(get_summary_data()))


@app.route("/api/universe/active")
def api_universe_active():
    """Returns active universe pool tickers with live indicators and bucket status."""
    pool_file = WATCHLIST_DIR / "luk_momentum_pool.json"
    pool = luk_eng.load_momentum_pool(pool_file)
    rows = []
    for sym, meta in pool.items():
        ev = build_luk_watchlists.load_and_evaluate_symbol(sym)
        if ev:
            ev["days_in_pool"] = meta.get("days_in_pool", 1)
            ev["first_added"] = meta.get("first_added", "")
            ev["reason"] = meta.get("last_seen_reason", "MANUAL")
            rows.append(ev)
        else:
            rows.append({
                "symbol": sym,
                "full_symbol": tv_export.format_tv_symbol(sym),
                "close": 0.0,
                "pct_change": 0.0,
                "atr_pct": 0.0,
                "dollar_vol_m": 0.0,
                "roc30": 0.0,
                "bucket": "UNKNOWN",
                "sector": "Unassigned",
                "theme": "--",
                "days_in_pool": meta.get("days_in_pool", 1),
                "reason": meta.get("last_seen_reason", "MANUAL"),
            })
    rows.sort(key=lambda r: (r.get("dollar_vol_m", 0.0)), reverse=True)
    return jsonify({"count": len(rows), "rows": _sanitize_json(rows)})


@app.route("/api/universe/prune", methods=["POST"])
def api_universe_prune():
    """Prunes specified tickers from active pool and stores in user-pruned list."""
    data = request.get_json(force=True, silent=True) or {}
    syms = [s.strip().upper() for s in data.get("symbols", []) if s.strip()]
    if not syms:
        return jsonify({"status": "error", "message": "No symbols provided"}), 400

    pool_file = WATCHLIST_DIR / "luk_momentum_pool.json"
    user_pruned_file = WATCHLIST_DIR / "luk_user_pruned.json"

    pool = luk_eng.load_momentum_pool(pool_file)
    user_pruned = set()
    if user_pruned_file.exists():
        try:
            with open(user_pruned_file, "r") as f:
                user_pruned = set(json.load(f))
        except Exception:
            user_pruned = set()

    for s in syms:
        s_clean = s.split(":")[-1].strip().upper()
        if s_clean in pool:
            del pool[s_clean]
        user_pruned.add(s_clean)

    luk_eng.save_momentum_pool(pool, pool_file)
    with open(user_pruned_file, "w") as f:
        json.dump(sorted(list(user_pruned)), f, indent=2)

    # Re-run pipeline to synchronize watchlists and summary immediately
    summary = build_luk_watchlists.run_luk_pipeline()
    _ROW_EVAL_CACHE.clear()
    return jsonify({
        "status": "ok",
        "pruned": syms,
        "active_count": len(pool),
        "summary": _sanitize_json(summary),
    })


@app.route("/api/universe/staging")
def api_universe_staging():
    """Returns newly discovered scan candidates awaiting user review and merge."""
    staging_file = WATCHLIST_DIR / "luk_staging_new.json"
    if not staging_file.exists():
        return jsonify({"count": 0, "rows": []})
    try:
        with open(staging_file, "r") as f:
            staging_rows = json.load(f)
    except Exception:
        staging_rows = []
    return jsonify({"count": len(staging_rows), "rows": _sanitize_json(staging_rows)})


@app.route("/api/universe/merge", methods=["POST"])
def api_universe_merge():
    """Merges selected staging tickers into the active universe."""
    data = request.get_json(force=True, silent=True) or {}
    syms = [s.strip().upper() for s in data.get("symbols", []) if s.strip()]
    if not syms:
        return jsonify({"status": "error", "message": "No symbols provided"}), 400

    pool_file = WATCHLIST_DIR / "luk_momentum_pool.json"
    staging_file = WATCHLIST_DIR / "luk_staging_new.json"
    user_pruned_file = WATCHLIST_DIR / "luk_user_pruned.json"

    pool = luk_eng.load_momentum_pool(pool_file)
    latest_mkt_date = build_luk_watchlists.get_latest_market_date() or time.strftime("%Y-%m-%d")

    # If symbols were previously in user_pruned, un-prune them because user is explicitly merging them!
    if user_pruned_file.exists():
        try:
            with open(user_pruned_file, "r") as f:
                user_pruned = set(json.load(f))
            for s in syms:
                s_clean = s.split(":")[-1].strip().upper()
                user_pruned.discard(s_clean)
            with open(user_pruned_file, "w") as f:
                json.dump(sorted(list(user_pruned)), f, indent=2)
        except Exception:
            pass

    for s in syms:
        s_clean = s.split(":")[-1].strip().upper()
        existing_meta = pool.get(s_clean, {})
        pool[s_clean] = {
            "first_added": existing_meta.get("first_added") or latest_mkt_date,
            "last_seen_date": latest_mkt_date,
            "last_eval_date": latest_mkt_date,
            "last_seen_reason": "USER_MERGED",
            "days_in_pool": existing_meta.get("days_in_pool", 1),
            "days_inactive": 0,
            "dollar_vol_m": existing_meta.get("dollar_vol_m", 0.0),
        }

    luk_eng.save_momentum_pool(pool, pool_file)

    # Remove from staging
    if staging_file.exists():
        try:
            with open(staging_file, "r") as f:
                staging_rows = json.load(f)
            merged_clean = set(s.split(":")[-1].strip().upper() for s in syms)
            remaining = [r for r in staging_rows if r["symbol"] not in merged_clean]
            with open(staging_file, "w") as f:
                json.dump(remaining, f, indent=2)
        except Exception:
            pass

    summary = build_luk_watchlists.run_luk_pipeline()
    _ROW_EVAL_CACHE.clear()
    return jsonify({
        "status": "ok",
        "merged": syms,
        "active_count": len(pool),
        "summary": _sanitize_json(summary),
    })


@app.route("/api/universe/discard_staging", methods=["POST"])
def api_universe_discard_staging():
    """Discards staging tickers, removes them from active pool, and records them in user-pruned list."""
    data = request.get_json(force=True, silent=True) or {}
    syms = [s.strip().upper() for s in data.get("symbols", []) if s.strip()]
    pool_file = WATCHLIST_DIR / "luk_momentum_pool.json"
    staging_file = WATCHLIST_DIR / "luk_staging_new.json"
    user_pruned_file = WATCHLIST_DIR / "luk_user_pruned.json"

    user_pruned = set()
    if user_pruned_file.exists():
        try:
            with open(user_pruned_file, "r") as f:
                user_pruned = set(json.load(f))
        except Exception:
            user_pruned = set()

    pool = luk_eng.load_momentum_pool(pool_file)
    discard_clean = set()
    for s in syms:
        s_clean = s.split(":")[-1].strip().upper()
        discard_clean.add(s_clean)
        user_pruned.add(s_clean)
        pool.pop(s_clean, None)

    luk_eng.save_momentum_pool(pool, pool_file)

    with open(user_pruned_file, "w") as f:
        json.dump(sorted(list(user_pruned)), f, indent=2)

    if staging_file.exists():
        try:
            with open(staging_file, "r") as f:
                staging_rows = json.load(f)
            remaining = [r for r in staging_rows if r["symbol"] not in discard_clean]
            with open(staging_file, "w") as f:
                json.dump(remaining, f, indent=2)
        except Exception:
            pass

    summary = build_luk_watchlists.run_luk_pipeline()
    _ROW_EVAL_CACHE.clear()
    return jsonify({
        "status": "ok",
        "discarded": syms,
        "active_count": summary.get("curated_pool_size", len(pool)),
        "summary": _sanitize_json(summary),
    })


@app.route("/api/reload_dataset", methods=["GET", "POST", "OPTIONS"])
def api_reload_dataset():
    _expire_stale_intraday_if_needed()
    _ROW_EVAL_CACHE.clear()
    data = get_summary_data()
    return jsonify({"status": "reloaded", "service": "Martin Luk Studio", "port": PORT})


@app.route("/api/refresh", methods=["POST", "GET"])
def api_refresh():
    t0 = time.time()
    limit_str = request.args.get("limit")
    limit = int(limit_str) if limit_str and limit_str.isdigit() else None
    summary = build_luk_watchlists.run_luk_pipeline(max_symbols=limit)
    _expire_stale_intraday_if_needed()
    _ROW_EVAL_CACHE.clear()
    elapsed = round(time.time() - t0, 2)
    return jsonify({
        "status": "ok",
        "elapsed_s": elapsed,
        "summary": _sanitize_json(summary),
    })


@app.route("/api/intraday/status")
def api_intraday_status():
    return jsonify(_sanitize_json(_intraday_status_payload()))


@app.route("/api/intraday/clear", methods=["POST", "GET"])
def api_intraday_clear():
    _clear_intraday_state(remove_file=True)
    return jsonify({"status": "ok", "intraday": _intraday_status_payload()})


@app.route("/api/intraday/pull", methods=["POST", "GET"])
def api_intraday_pull():
    data = request.get_json(force=True, silent=True) or {}
    scope_arg = str(data.get("scope") or request.args.get("scope") or "all_buckets").strip().lower()
    list_scope = str(data.get("list_scope") or request.args.get("list_scope") or "curated").strip().lower()
    force_raw = data.get("force", request.args.get("force", "0"))
    force = str(force_raw).strip().lower() in ("1", "true", "yes")

    if scope_arg not in ("all_buckets", "leading", "mediocre", "lagging"):
        scope_arg = "all_buckets"

    syms = _read_watchlist_symbols(scope_arg, scope=list_scope)
    res = _fetch_intraday_for_symbols(syms, scope_label=scope_arg, force=force)
    res["intraday"] = _intraday_status_payload()
    return jsonify(_sanitize_json(res))


@app.route("/api/watchlist/<category>")
def api_watchlist(category: str):
    cat_clean = category.strip().lower()
    scope = request.args.get("scope", "curated").strip().lower()
    intraday_arg = request.args.get("intraday", "").strip().lower()
    _expire_stale_intraday_if_needed()
    with _INTRADAY_LOCK:
        has_intraday = bool(_INTRADAY_STATE["bars"])
    use_intraday = has_intraday if intraday_arg == "" else (intraday_arg in ("1", "true", "yes"))
    min_rvol_param = request.args.get("min_rvol", default=None, type=float)
    min_rvol = 1.5 if min_rvol_param is None else float(min_rvol_param)

    symbols = _read_watchlist_symbols(cat_clean, scope=scope)

    enriched = []
    for s in symbols[:600]:
        ev = _evaluate_symbol_live(s, use_intraday=use_intraday)
        if ev:
            enriched.append(ev)

    if cat_clean == "strong_rvol":
        enriched = [r for r in enriched if float(r.get("proj_rvol", 0.0) or 0.0) >= min_rvol]
        enriched.sort(key=lambda r: (r.get("proj_rvol", 0.0), r.get("pct_change", 0.0), r.get("dollar_vol_m", 0.0)), reverse=True)
    elif cat_clean == "potent":
        enriched.sort(key=lambda r: (r.get("pct_change", 0.0), r.get("dollar_vol_m", 0.0)), reverse=True)
    elif cat_clean in ("consider_long", "consider_short"):
        key_name = "long_setup" if cat_clean == "consider_long" else "short_setup"
        enriched.sort(key=lambda r: (r[key_name]["quality_score"] if r.get(key_name) else 0), reverse=True)
    elif cat_clean == "weekly_leaders":
        enriched.sort(key=lambda r: (r.get("roc30", 0.0), r.get("dollar_vol_m", 0.0)), reverse=True)

    return jsonify({
        "status": "ok",
        "category": cat_clean,
        "scope": scope,
        "count": len(enriched),
        "total_symbols": len(symbols),
        "intraday": _sanitize_json(_intraday_status_payload()),
        "rows": _sanitize_json(enriched),
    })


@app.route("/api/bars/<symbol>")
def api_bars(symbol: str):
    intraday_arg = request.args.get("intraday", "").strip().lower()
    _expire_stale_intraday_if_needed()
    with _INTRADAY_LOCK:
        has_intraday = bool(_INTRADAY_STATE["bars"])
    use_intraday = has_intraday if intraday_arg == "" else (intraday_arg in ("1", "true", "yes"))

    sym, df, is_live, bar_et, intraday_time_et = _load_symbol_bars_with_intraday(symbol, use_intraday=use_intraday)
    if df is None or len(df) < 20:
        return jsonify({"status": "not_found", "symbol": sym}), 404

    ind_df = luk_eng.compute_indicators(df)
    last = ind_df.iloc[-1]
    bucket = luk_eng.classify_bucket(last)
    long_setup = luk_eng.evaluate_consider_long(ind_df)
    short_setup = luk_eng.evaluate_consider_short(ind_df)
    prox = luk_eng.compute_ma_and_gap_proximity(ind_df, max_atr_dist=0.10)
    vol_profiles = hvc_screener._load_intraday_vol_profiles()
    is_live_projection = bool(is_live and bar_et is not None and str(df.index[-1])[:10] == bar_et.strftime("%Y-%m-%d"))
    rvol_info = luk_eng.compute_hvc_style_rvol(
        df,
        now_et=bar_et,
        stock_curve=vol_profiles.get(sym),
        is_intraday=is_live_projection,
    )
    h1_df = None
    try:
        from live_charts.pine_indicators import _load_1h_df
        h1_df = _load_1h_df(sym)
    except Exception:
        h1_df = None
    mc = luk_eng.compute_luk_masterclass_metrics(df, df_1h=h1_df, symbol=sym)

    # Compute weekly 9 EMA aligned by date for subtle dashed chart overlay
    w9_by_date: dict[str, float] = {}
    try:
        wk_close = df["close"].astype(float).resample("W-FRI").last().dropna()
        if len(wk_close) >= 4:
            wk_e9 = wk_close.ewm(span=9, adjust=False).mean()
            wk_daily = wk_e9.reindex(df.index, method="ffill")
            for k_idx, wv in wk_daily.dropna().items():
                w9_by_date[str(k_idx)[:10]] = round(float(wv), 2)
    except Exception:
        w9_by_date = {}

    tail_df = ind_df.tail(500)
    bar_map: dict[str, dict[str, Any]] = {}
    for dt_idx, row in tail_df.iterrows():
        date_str = str(dt_idx)[:10]
        ema9_v = row.get("ema9")
        ema21_v = row.get("ema21")
        ema50_v = row.get("ema50")
        ema150_v = row.get("ema150")
        sma50_v = row.get("sma50")
        sma200_v = row.get("sma200")
        bar_map[date_str] = {
            "date": date_str,
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": int(row["volume"]),
            "ema9": round(float(ema9_v), 2) if ema9_v is not None and not pd.isna(ema9_v) else None,
            "ema21": round(float(ema21_v), 2) if ema21_v is not None and not pd.isna(ema21_v) else None,
            "ema50": round(float(ema50_v), 2) if ema50_v is not None and not pd.isna(ema50_v) else None,
            "ema150": round(float(ema150_v), 2) if ema150_v is not None and not pd.isna(ema150_v) else None,
            "sma50": round(float(sma50_v), 2) if sma50_v is not None and not pd.isna(sma50_v) else None,
            "sma200": round(float(sma200_v), 2) if sma200_v is not None and not pd.isna(sma200_v) else None,
            "w_ema9": w9_by_date.get(date_str),
            "avwap": None,
        }
    bars = [bar_map[k] for k in sorted(bar_map.keys())]

    sector = labels.sector(sym) or "Unassigned"
    themes_list = labels.themes(sym) or []
    theme = ", ".join(themes_list[:2]) if themes_list else "Unassigned"

    return jsonify(_sanitize_json({
        "status": "ok",
        "symbol": sym,
        "sector": sector,
        "theme": theme,
        "bucket": bucket,
        "long_setup": long_setup,
        "short_setup": short_setup,
        "is_intraday": is_live,
        "intraday_time_et": intraday_time_et,
        **rvol_info,
        **mc,
        **prox,
        "bars": bars,
    }))


@app.route("/api/focus_prep")
def api_focus_prep():
    from live_charts.focus_plan_store import build_focus_prep_board
    from live_charts.watchlist_store import WatchlistStore

    refresh = request.args.get("refresh", "0").strip() in ("1", "true", "yes")
    wl_name = request.args.get("watchlist", "Focus").strip() or "Focus"
    ws = WatchlistStore()
    syms = ws.get_symbols(wl_name)
    board = build_focus_prep_board(syms, force_refresh=refresh)
    board["watchlist_name"] = wl_name
    return jsonify(_sanitize_json(board))


@app.route("/api/focus_prep/note", methods=["POST"])
def api_focus_prep_note():
    from live_charts.focus_plan_store import save_focus_note

    body = request.get_json(silent=True) or {}
    sym = str(body.get("symbol") or "").strip().upper()
    if not sym:
        return jsonify({"ok": False, "error": "symbol required"}), 400
    entry = save_focus_note(
        symbol=sym,
        long_trigger=body.get("long_trigger"),
        short_flip=body.get("short_flip"),
        inverse_proxy=body.get("inverse_proxy"),
        notes=body.get("notes"),
        pinned=body.get("pinned"),
    )
    return jsonify({"ok": True, "symbol": sym, "entry": entry})


@app.route("/api/export/<category>")
def api_export(category: str):
    cat_clean = category.strip().lower()
    scope = request.args.get("scope", "curated").strip().lower()
    if cat_clean == "strong_rvol":
        symbols = _read_watchlist_symbols("strong_rvol", scope=scope)
        _expire_stale_intraday_if_needed()
        with _INTRADAY_LOCK:
            use_intraday = bool(_INTRADAY_STATE["bars"])
        rows = []
        for s in symbols[:600]:
            ev = _evaluate_symbol_live(s, use_intraday=use_intraday)
            if ev and float(ev.get("proj_rvol", 0.0) or 0.0) >= 1.5:
                rows.append(ev)
        rows.sort(key=lambda r: r.get("proj_rvol", 0.0), reverse=True)
        txt = tv_export.build_tv_watchlist_text(rows, header_comment=f"Martin Luk: Strong RVOL ({len(rows)} stocks)")
        return Response(
            txt,
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="luk_strong_rvol.txt"'},
        )
    fname_map = {
        "consider_long": "luk_consider_long.txt",
        "consider_short": "luk_consider_short.txt",
        "potent": "luk_potent.txt",
        "weekly_leaders": "luk_weekly_leaders.txt",
        "leading": "luk_leading.txt",
        "mediocre": "luk_mediocre.txt",
        "lagging": "luk_lagging.txt",
    }
    if scope == "all" and cat_clean in ("consider_long", "consider_short", "leading", "mediocre", "lagging"):
        filename = f"luk_all_{cat_clean}.txt"
    else:
        filename = fname_map.get(cat_clean, "luk_consider_long.txt")
    path = WATCHLIST_DIR / filename
    if not path.exists():
        get_summary_data()
    return send_file(path, as_attachment=True, download_name=filename, mimetype="text/plain")


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Martin Luk 5-Layer Stock Selection & Watchlist Studio</title>
<script src="https://unpkg.com/lightweight-charts@4.2.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #070b12;
    --panel: #0d131f;
    --panel2: #131c2e;
    --border: #1e293b;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pos: #10b981;
    --neg: #ef4444;
    --warn: #f59e0b;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    height: 100vh; width: 100vw; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12px;
  }
  .app-shell { display: flex; flex-direction: column; height: 100vh; }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 16px; background: var(--panel); border-bottom: 1px solid var(--border);
    gap: 12px;
  }
  .title-group { display: flex; align-items: center; gap: 8px; }
  .title-group h1 { font-size: 14px; font-weight: 700; color: #fff; letter-spacing: 0.2px; }
  .badge {
    padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 600;
  }
  .badge-bull { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
  .badge-mixed { background: rgba(245, 158, 11, 0.15); color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); }
  .badge-bear { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
  .regime-box {
    display: flex; align-items: center; gap: 10px; background: var(--panel2);
    padding: 4px 12px; border-radius: 6px; border: 1px solid var(--border);
  }
  .regime-text { font-size: 11px; font-weight: 600; }
  .btn {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    padding: 5px 12px; border-radius: 4px; cursor: pointer; font-size: 11px; font-weight: 600;
    transition: all 0.15s;
  }
  .btn:hover { background: #1e293b; color: #fff; border-color: var(--accent); }
  .btn-accent { background: #0284c7; color: #fff; border-color: #38bdf8; }
  .btn-accent:hover { background: #0369a1; }
  .btn-purple { background: #4338ca; color: #fff; border-color: #6366f1; }
  .btn-purple:hover { background: #3730a3; }

  /* MODAL STYLES */
  .modal-backdrop {
    position: fixed; top: 0; left: 0; width: 100vw; height: 100vh;
    background: rgba(3, 7, 18, 0.85); backdrop-filter: blur(4px);
    display: flex; align-items: center; justify-content: center; z-index: 1000;
  }
  .modal-card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
    width: 92vw; max-width: 1150px; height: 82vh; display: flex; flex-direction: column;
    box-shadow: 0 20px 25px -5px rgba(0, 0, 0, 0.6), 0 8px 10px -6px rgba(0, 0, 0, 0.6);
  }
  .modal-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 12px 18px; border-bottom: 1px solid var(--border); background: var(--panel2);
  }
  .modal-tabs { display: flex; gap: 8px; }
  .modal-tab-btn {
    padding: 6px 14px; background: transparent; border: 1px solid var(--border);
    color: var(--muted); border-radius: 4px; font-size: 11px; font-weight: 600; cursor: pointer;
  }
  .modal-tab-btn.active {
    background: var(--accent); color: #000; border-color: var(--accent);
  }
  .modal-controls {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 18px; border-bottom: 1px solid var(--border); background: var(--bg);
  }
  .modal-body { flex: 1; overflow-y: auto; padding: 0; }
  .filter-chip {
    padding: 3px 8px; border-radius: 4px; border: 1px solid var(--border);
    background: var(--panel2); color: var(--muted); font-size: 10px; cursor: pointer;
  }
  .filter-chip.active {
    background: #1e293b; color: #fff; border-color: var(--accent);
  }
  .btn-prune {
    padding: 3px 8px; border-radius: 4px; border: 1px solid rgba(239, 68, 68, 0.3);
    background: rgba(239, 68, 68, 0.15); color: #f87171; cursor: pointer; font-size: 10px; font-weight: 600;
  }
  .btn-prune:hover { background: #ef4444; color: #fff; }
  .btn-merge {
    padding: 3px 8px; border-radius: 4px; border: 1px solid rgba(16, 185, 129, 0.3);
    background: rgba(16, 185, 129, 0.15); color: #34d399; cursor: pointer; font-size: 10px; font-weight: 600;
  }
  .btn-merge:hover { background: #10b981; color: #fff; }
  .btn-discard {
    padding: 3px 8px; border-radius: 4px; border: 1px solid rgba(239, 68, 68, 0.3);
    background: rgba(239, 68, 68, 0.15); color: #f87171; cursor: pointer; font-size: 10px; font-weight: 600;
  }
  .btn-discard:hover { background: #ef4444; color: #fff; }

  .main-split { display: flex; flex: 1; overflow: hidden; }
  .left-pane {
    width: 60%; display: flex; flex-direction: column; border-right: 1px solid var(--border);
    background: var(--bg);
  }
  .tabs-bar {
    display: flex; background: var(--panel); border-bottom: 1px solid var(--border);
    overflow-x: auto;
  }
  .tab-btn {
    padding: 7px 10px; background: transparent; border: none; color: var(--muted);
    font-size: 11px; font-weight: 600; cursor: pointer; white-space: nowrap;
    border-bottom: 2px solid transparent; transition: all 0.15s;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); background: var(--panel2); }
  .filter-bar {
    display: flex; align-items: center; justify-content: space-between; padding: 6px 12px;
    background: var(--panel2); border-bottom: 1px solid var(--border); gap: 10px;
  }
  .filter-input {
    background: var(--panel); border: 1px solid var(--border); color: #fff;
    padding: 4px 8px; border-radius: 4px; font-size: 11px; width: 180px; outline: none;
  }
  .table-container { flex: 1; overflow-y: auto; }
  table { width: 100%; border-collapse: collapse; text-align: left; }
  th {
    position: sticky; top: 0; background: var(--panel); color: var(--muted);
    font-size: 10px; font-weight: 700; text-transform: uppercase; padding: 6px 10px;
    border-bottom: 1px solid var(--border); z-index: 2;
  }
  td {
    padding: 6px 10px; border-bottom: 1px solid rgba(30, 41, 59, 0.5);
    font-size: 11px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  tr:hover { background: rgba(56, 189, 248, 0.08); cursor: pointer; }
  tr.selected { background: rgba(56, 189, 248, 0.16); }
  .sym-col { font-weight: 700; color: #fff; }
  .pos-txt { color: var(--pos); }
  .neg-txt { color: var(--neg); }
  .warn-txt { color: var(--warn); }
  .accent-txt { color: var(--accent); }
  .right-pane {
    width: 40%; display: flex; flex-direction: column; background: var(--panel);
  }
  .plan-card {
    padding: 10px 14px; background: var(--panel2); border-bottom: 1px solid var(--border);
  }
  .plan-hdr { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .plan-sym { font-size: 16px; font-weight: 800; color: #fff; }
  .plan-grid {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-top: 8px;
  }
  .plan-metric {
    background: var(--panel); padding: 5px 8px; border-radius: 4px; border: 1px solid var(--border);
  }
  .plan-lbl { font-size: 9px; color: var(--muted); text-transform: uppercase; margin-bottom: 2px; }
  .plan-val { font-size: 12px; font-weight: 700; font-family: ui-monospace, monospace; }
  .chart-container { flex: 1; position: relative; padding: 8px 10px 10px 10px; display: flex; flex-direction: column; min-height: 0; }
  .chart-toolbar { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 6px; flex-wrap: wrap; }
  .chart-wrap { flex: 1; position: relative; width: 100%; min-height: 260px; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; background: #0d131f; }
  .ohlc-readout { font-size: 10px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--muted); white-space: nowrap; }
  .zoom-btns { display: flex; align-items: center; gap: 4px; }
  .zoom-btn { background: var(--panel2); border: 1px solid var(--border); color: var(--muted); border-radius: 4px; padding: 2px 6px; font-size: 10px; font-weight: 600; cursor: pointer; }
  .zoom-btn:hover { color: #fff; border-color: var(--accent); }
  .legend {
    display: flex; gap: 10px; font-size: 10px; color: var(--muted); margin-bottom: 0;
    align-items: center; flex-wrap: wrap;
  }
  .legend-item { display: flex; align-items: center; gap: 4px; }
  .dot { width: 8px; height: 8px; border-radius: 50%; }
</style>
</head>
<body>
<div class="app-shell">
  <!-- TOPBAR -->
  <header class="topbar">
    <div class="title-group">
      <h1>👑 Martin Luk Studio</h1>
      <span style="color:var(--muted); font-size:11px;">5-Layer Stock Selection &amp; Watchlists</span>
    </div>

    <div class="regime-box" id="regimeBox">
      <span class="regime-text" id="regimeTitle">Market Regime: Loading...</span>
      <span class="badge" id="regimeBadge">--</span>
      <span style="color:var(--muted); font-size:10px;" id="regimeRatio">Lead/Lag: --</span>
    </div>

    <div style="display:flex; gap:6px; align-items:center; flex-wrap:wrap;">
      <span class="badge badge-mixed" id="intradayBadge" style="cursor:pointer;" onclick="toggleIntradayOverlay()" title="Click to toggle Live Intraday vs Local EOD bars">EOD</span>
      <button class="btn btn-accent" id="btnPullIntraday" onclick="pullIntraday(this)" title="Pull live yfinance intraday bars for Leading, Mediocre &amp; Lagging (all curated buckets)">📡 Pull Intraday</button>
      <select id="autoIntradaySelect" class="filter-input" style="width:82px; padding:4px 6px;" onchange="setAutoIntraday(this.value)" title="Auto-refresh intraday quotes on a safe yfinance interval">
        <option value="0" selected>Auto: Off</option>
        <option value="300">Auto: 5m</option>
        <option value="600">Auto: 10m</option>
        <option value="900">Auto: 15m</option>
      </select>
      <button class="btn btn-purple" onclick="openUniverseModal()">⚙️ Universe &amp; Staging (<span id="stagingBadge">0</span> new)</button>
      <button class="btn" onclick="refreshPipeline(this)">⚡ Scan &amp; Refresh</button>
      <button class="btn" onclick="copyCurrentWatchlist()">📋 Copy for TV</button>
      <button class="btn" onclick="downloadCurrentWatchlist()" title="Download watchlist grouped by Theme into TradingView section dividers">⬇️ Download by Theme .txt</button>
    </div>
  </header>

  <!-- MAIN SPLIT -->
  <div class="main-split">
    <!-- LEFT: WATCHLIST SELECTOR & TABLE -->
    <div class="left-pane">
      <div class="tabs-bar">
        <button class="tab-btn active" onclick="switchTab('consider_long', this)">🎯 Consider Long (<span id="cnt_long">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('consider_short', this)">🎯 Consider Short (<span id="cnt_short">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('potent', this)">⚡ Potent Movers (<span id="cnt_potent">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('weekly_leaders', this)">🏆 Weekly Leaders (<span id="cnt_leaders">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('leading', this)">👑 Leading (<span id="cnt_lead">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('mediocre', this)">⚖️ Mediocre (<span id="cnt_med">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('lagging', this)">🔻 Lagging (<span id="cnt_lag">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('strong_rvol', this)">🔥 Strong RVOL (<span id="cnt_rvol">0</span>)</button>
        <button class="tab-btn" onclick="switchTab('focus_prep', this)">🎯 Focus Prep (360°)</button>
      </div>

      <div class="filter-bar">
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
          <input type="text" id="filterInput" class="filter-input" placeholder="Search symbol or setup..." onkeyup="filterTable()">
          <select id="scopeSelect" class="filter-input" style="width:155px; font-weight:600; color:var(--accent);" onchange="changeScope()">
            <option value="curated" selected>👑 Luk Curated Pool</option>
            <option value="all">🌐 All Liquid Market</option>
          </select>
          <select id="focusSelect" class="filter-input" style="width:130px;" onchange="filterTable()">
            <option value="all" selected>All Candidates</option>
            <option value="prime">🎯 Top Focus (5-8)</option>
          </select>
          <select id="proxSelect" class="filter-input" style="width:150px;" onchange="filterTable()" title="Filter stocks close to a Moving Average or unfilled Support/Resistance Gap">
            <option value="all" selected>Proximity: All</option>
            <option value="ma_or_gap">🎯 Near MA or Gap</option>
            <option value="any_ma">〰️ Near Any MA</option>
            <option value="gap">🧱 Near Any Gap (Sup/Res/Unf)</option>
            <option value="gap_support">🟩 Near Support Gap</option>
            <option value="gap_resistance">🟥 Near Resistance Gap</option>
            <option value="gap_unfilled">⬜ Near Unfilled Gap</option>
            <option value="EMA9">Near 9 EMA</option>
            <option value="EMA21">Near 21 EMA</option>
            <option value="EMA50">Near 50 EMA</option>
            <option value="SMA50">Near 50 SMA</option>
            <option value="EMA150">Near 150 EMA</option>
            <option value="SMA200">Near 200 SMA</option>
          </select>
          <div style="display:flex; align-items:center; gap:4px;">
            <span style="font-size:11px; color:var(--muted); font-weight:600;">Max ATR:</span>
            <input type="number" id="maxAtrDistInput" class="filter-input" style="width:58px;" value="0.10" step="0.05" min="0.01" oninput="filterTable()" title="Max distance in ATR multiples (default 0.10x ATR)">
          </div>
          <div style="display:flex; align-items:center; gap:4px;">
            <span style="font-size:11px; color:var(--muted); font-weight:600;">Min RVOL:</span>
            <input type="number" id="minRvolInput" class="filter-input" style="width:58px;" placeholder="0.0" step="0.25" min="0" oninput="filterTable()" title="Filter by HVC-style projected RVOL">
          </div>
          <div style="display:flex; align-items:center; gap:4px;">
            <span style="font-size:11px; color:var(--muted); font-weight:600;">Min ATR%:</span>
            <input type="number" id="minAtrInput" class="filter-input" style="width:55px;" placeholder="0.0" step="0.5" min="0" oninput="filterTable()">
          </div>
          <label class="filter-chip" style="display:inline-flex;align-items:center;gap:4px;" title="Martin Luk UCT whipsaw filter (empirically <35% = +0.343R PF 1.55 vs >=35% = +0.148R PF 1.24): hide names that undercut &amp; whip-close above prior day's low >=35% of the last 20 sessions"><input type="checkbox" id="chkHideChoppy" onchange="filterTable()"> Hide Choppy (≥35%)</label>
          <label class="filter-chip" style="display:inline-flex;align-items:center;gap:4px;" title="CBRS pattern: 42D >= +10% strong leader with quiet 3D pullback (-1%..-10%) on light volume"><input type="checkbox" id="chkQuietPb" onchange="filterTable()"> Quiet 42D/3D PB</label>
          <label class="filter-chip" style="display:inline-flex;align-items:center;gap:4px;" title="PANW trap guard: hide names broken below 21E while floating >3% above Weekly 9 EMA"><input type="checkbox" id="chkW9Safe" onchange="filterTable()"> W9 Safe</label>
        </div>
        <span style="color:var(--muted); font-size:11px;" id="tableCount">Showing 0 rows</span>
      </div>

      <div class="table-container">
        <table>
          <thead>
            <tr id="tableHeaderRow">
              <th>Symbol</th>
              <th>Price</th>
              <th>1D Chg %</th>
              <th>ATR %</th>
              <th>Proj RVOL</th>
              <th>Near MA / Gap</th>
              <th>Chop%</th>
              <th>W9 Dist</th>
              <th>42D / 3D</th>
              <th>$ Vol (20D)</th>
              <th>Setup / OWL Tags</th>
              <th>Sector</th>
              <th>Theme</th>
            </tr>
          </thead>
          <tbody id="tableBody"></tbody>
        </table>
      </div>
    </div>

    <!-- RIGHT: TRADE PLAN & CHART -->
    <div class="right-pane">
      <div class="plan-card" id="planCard">
        <div class="plan-hdr">
          <div style="display:flex; align-items:center; gap:8px;">
            <span class="plan-sym" id="planSym">--</span>
            <span class="badge badge-bull" id="planBucket">LEAD</span>
          </div>
          <span style="color:var(--accent); font-weight:700;" id="planSetupName">Select a stock</span>
        </div>
        <div class="plan-grid" style="grid-template-columns: repeat(3, 1fr);">
          <div class="plan-metric"><div class="plan-lbl">Sector</div><div class="plan-val" style="color:#38bdf8;" id="planSector">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Primary Theme</div><div class="plan-val" style="color:#cbd5e1;" id="planTheme">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Stage / Bucket</div><div class="plan-val" id="planBucketVal">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Setup Alignment</div><div class="plan-val accent-txt" id="planSetupType">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Proj RVOL (HVC)</div><div class="plan-val" id="planRvol">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Nearest MA / Gap</div><div class="plan-val" id="planNearestLvl">--</div></div>
        </div>
      </div>

      <div class="chart-container">
        <div class="chart-toolbar">
          <div class="legend">
            <div class="legend-item"><div class="dot" style="background:#38bdf8;"></div> 9 EMA</div>
            <div class="legend-item"><div class="dot" style="background:#f97316;"></div> 21 EMA</div>
            <div class="legend-item"><div class="dot" style="background:#10b981;"></div> 50 EMA</div>
            <div class="legend-item"><div class="dot" style="background:#a855f7;"></div> 150 EMA</div>
            <div class="legend-item"><div class="dot" style="background:rgba(34,197,94,0.35); border:1px solid #22c55e; border-radius:2px;"></div> Support Gap</div>
            <div class="legend-item"><div class="dot" style="background:rgba(239,68,68,0.35); border:1px solid #ef4444; border-radius:2px;"></div> Resistance Gap</div>
            <div class="legend-item"><div class="dot" style="background:rgba(148,163,184,0.35); border:1px solid #94a3b8; border-radius:2px;"></div> Unfilled Gap</div>
          </div>
          <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
            <span id="ohlcReadout" class="ohlc-readout">--</span>
            <div class="zoom-btns">
              <label style="display:flex; align-items:center; gap:3px; font-size:10px; color:var(--muted); cursor:pointer; margin-right:4px;">
                <input type="checkbox" id="chkShowGaps" checked onchange="toggleChartGaps(this.checked)"> Gaps
              </label>
              <button class="zoom-btn" onclick="setChartRange(60)">60D</button>
              <button class="zoom-btn" onclick="setChartRange(125)">6M</button>
              <button class="zoom-btn" onclick="setChartRange(252)">1Y</button>
              <button class="zoom-btn" onclick="setChartRange('all')">All</button>
              <button class="zoom-btn" onclick="resetChartZoom()">Reset</button>
            </div>
          </div>
        </div>
        <div id="candleChart" class="chart-wrap"></div>
      </div>
    </div>
  </div>
</div>

<script>
let curTab = "consider_long";
let curScope = "curated";
let summaryData = null;
let allRows = [];
let filteredRows = [];
let selectedSym = null;
let curBars = [];
let curActiveGaps = [];
let lwcChart = null;
let candleSeries = null;
let volSeries = null;
let ema9Series = null;
let ema21Series = null;
let ema50Series = null;
let ema150Series = null;
let w9EmaSeries = null;
let gapPrimitive = null;
let prevBarCount = null;
let chartReqSeq = 0;
let showGapsOnChart = true;
const MIN_RIGHT_OFFSET = 10;
let useIntradayOverlay = true;
let intradayStatus = { active: false };
let autoIntradayTimer = null;

function updateIntradayBadge(st) {
  if (st) intradayStatus = st;
  const b = document.getElementById("intradayBadge");
  if (!b) return;
  if (intradayStatus && intradayStatus.active && useIntradayOverlay) {
    b.className = "badge badge-bull";
    b.textContent = `🟢 LIVE ${intradayStatus.fetched_at_et || ""} (${intradayStatus.fetched_count || 0})`;
  } else if (intradayStatus && intradayStatus.active && !useIntradayOverlay) {
    b.className = "badge badge-mixed";
    b.textContent = `EOD (Live Paused · ${intradayStatus.fetched_count || 0})`;
  } else {
    b.className = "badge badge-mixed";
    b.textContent = "EOD";
  }
}

async function loadIntradayStatus() {
  try {
    const res = await fetch("/api/intraday/status");
    const st = await res.json();
    updateIntradayBadge(st);
  } catch (e) {
    console.error("Intraday status error:", e);
  }
}

async function toggleIntradayOverlay() {
  if (!intradayStatus || !intradayStatus.active) {
    await pullIntraday(document.getElementById("btnPullIntraday"));
    return;
  }
  useIntradayOverlay = !useIntradayOverlay;
  updateIntradayBadge(intradayStatus);
  await loadWatchlistData(curTab);
  await refreshStrongRvolCount();
}

async function pullIntraday(btnElem, forcePull = false) {
  const btn = btnElem || document.getElementById("btnPullIntraday");
  if (btn) {
    btn.textContent = "⏳ Pulling Intraday...";
    btn.disabled = true;
  }
  try {
    const pullScope = "all_buckets";
    const res = await fetch("/api/intraday/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ scope: pullScope, list_scope: curScope, force: forcePull })
    });
    const d = await res.json();
    if (d.intraday) updateIntradayBadge(d.intraday);
    useIntradayOverlay = true;
    updateIntradayBadge();
    await loadWatchlistData(curTab);
    await refreshStrongRvolCount();
  } catch (e) {
    console.error("Intraday pull error:", e);
  } finally {
    if (btn) {
      btn.textContent = "📡 Pull Intraday";
      btn.disabled = false;
    }
  }
}

function setAutoIntraday(secStr) {
  if (autoIntradayTimer) {
    clearInterval(autoIntradayTimer);
    autoIntradayTimer = null;
  }
  const secs = parseInt(secStr, 10) || 0;
  if (secs > 0) {
    autoIntradayTimer = setInterval(() => {
      pullIntraday(document.getElementById("btnPullIntraday"), false);
    }, secs * 1000);
  }
}

async function refreshStrongRvolCount() {
  try {
    const intrParam = useIntradayOverlay ? "1" : "0";
    const res = await fetch(`/api/watchlist/strong_rvol?scope=${curScope}&intraday=${intrParam}`);
    const d = await res.json();
    const el = document.getElementById("cnt_rvol");
    if (el) el.textContent = d.count || 0;
  } catch (e) {
    console.error("Strong RVOL count error:", e);
  }
}

async function loadSummary() {
  try {
    const res = await fetch("/api/summary");
    summaryData = await res.json();
    updateHeaderAndCounts();
  } catch (e) {
    console.error("Summary error:", e);
  }
}

function updateHeaderAndCounts() {
  if (!summaryData) return;
  const isCurated = curScope === "curated";
  const reg = summaryData.market_regime || summaryData.market_regime_pool || {};
  document.getElementById("regimeTitle").textContent = "Market: " + (reg.regime || "UNKNOWN");
  const badge = document.getElementById("regimeBadge");
  badge.textContent = reg.action || "--";
  if ((reg.regime || "").includes("BULL")) {
    badge.className = "badge badge-bull";
  } else if ((reg.regime || "").includes("BEAR")) {
    badge.className = "badge badge-bear";
  } else {
    badge.className = "badge badge-mixed";
  }
  let indexInfo = "";
  if (reg.spy_status && reg.spy_status !== "UNKNOWN") {
    indexInfo = `SPY: ${reg.spy_status.replace("BEAR ", "").replace("BULL ", "")} | QQQ: ${reg.qqq_status.replace("BEAR ", "").replace("BULL ", "")} | `;
  }
  document.getElementById("regimeRatio").textContent = `${indexInfo}Breadth: ${reg.breadth_ratio}% (${reg.lead_count}L / ${reg.lag_count}S)`;

  const c = isCurated ? (summaryData.counts || {}) : (summaryData.all_counts || summaryData.counts || {});
  const poolCounts = summaryData.counts || {};
  document.getElementById("cnt_long").textContent = c.consider_long || 0;
  document.getElementById("cnt_short").textContent = c.consider_short || 0;
  document.getElementById("cnt_potent").textContent = poolCounts.potent || 0;
  document.getElementById("cnt_leaders").textContent = poolCounts.weekly_leaders || 0;
  document.getElementById("cnt_lead").textContent = c.leading || 0;
  document.getElementById("cnt_med").textContent = c.mediocre || 0;
  document.getElementById("cnt_lag").textContent = c.lagging || 0;
  const stgBadge = document.getElementById("stagingBadge");
  if (stgBadge) stgBadge.textContent = summaryData.staging_count || 0;
}

async function changeScope() {
  curScope = document.getElementById("scopeSelect").value;
  updateHeaderAndCounts();
  await loadWatchlistData(curTab);
  refreshStrongRvolCount();
}

async function switchTab(tab, btnElem) {
  curTab = tab;
  document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
  if (btnElem) {
    btnElem.classList.add("active");
  } else {
    const activeBtn = document.querySelector(`.tab-btn[onclick*="${tab}"]`);
    if (activeBtn) activeBtn.classList.add("active");
  }
  await loadWatchlistData(tab);
}

async function loadWatchlistData(cat) {
  const tbody = document.getElementById("tableBody");
  const theadRow = document.getElementById("tableHeaderRow");
  if (cat === "focus_prep") {
    if (theadRow) {
      theadRow.innerHTML = "<th>Symbol</th><th>Price</th><th>Bias</th><th>RS</th><th colspan='2'>Long Trigger</th><th>Chop%</th><th>W9 Dist</th><th>Luk Lists</th><th colspan='2'>Short Flip / Proxy</th><th colspan='2'>OWL Tags</th>";
    }
    tbody.innerHTML = "<tr><td colspan='13' style='text-align:center; padding:20px; color:var(--muted);'>Loading 360° Focus Prep Board...</td></tr>";
    try {
      const res = await fetch("/api/focus_prep?watchlist=Focus");
      const d = await res.json();
      const clusters = d.clusters || [];
      const pws = d.peer_warnings || [];
      const warnRow = pws.length
        ? `<tr><td colspan="13" style="background:rgba(245,158,11,0.14);color:#fde68a;font-size:10px;padding:6px 10px;">⚠ Peer Dedup: ${pws.map(w => `${w.theme}: ${w.message}`).join(" | ")}</td></tr>`
        : "";
      let html = warnRow;
      let total = 0;
      clusters.forEach(cl => {
        html += `<tr><td colspan="13" style="background:#131c2e;color:#38bdf8;font-weight:700;padding:5px 10px;">${cl.theme} (${cl.count})</td></tr>`;
        (cl.items || []).forEach(it => {
          total += 1;
          const bCol = it.bias_360 === "LONG" ? "#4ade80" : (it.bias_360 === "SHORT" ? "#f87171" : (it.bias_360 === "TWO-WAY" ? "#38bdf8" : "#fbbf24"));
          const lukStr = (it.luk_lists || []).join(", ") || "—";
          const owlStr = (it.owl_tags || []).slice(0, 4).join(" · ") || "—";
          const invStr = it.inverse_proxy ? ` (→${it.inverse_proxy})` : "";
          const chopC = it.is_choppy ? "neg-txt" : "";
          const w9C = it.weekly_air_gap ? "neg-txt" : "";
          html += `<tr onclick="inspectSymbol('${it.symbol}')">
            <td class="sym-col">${it.symbol} <a href="http://127.0.0.1:8799" target="_blank" onclick="event.stopPropagation();" style="color:#38bdf8;font-size:9px;text-decoration:none;" title="Open 8799 Live Charts">↗8799</a></td>
            <td>$${it.last_price != null ? Number(it.last_price).toFixed(2) : "--"}</td>
            <td style="color:${bCol};font-weight:700;">${it.bias_360}</td>
            <td>RS ${it.rs_rating ?? "--"}</td>
            <td colspan="2" style="color:#cbd5e1;font-size:10px;">L: ${it.long_trigger || "—"}</td>
            <td class="${chopC}">${it.chop_uc_rate_20d != null ? it.chop_uc_rate_20d.toFixed(0) + "%" : "--"}${it.is_choppy ? "⚠" : ""}</td>
            <td class="${w9C}">${it.dist_w9_pct != null ? (it.dist_w9_pct >= 0 ? "+" : "") + it.dist_w9_pct.toFixed(1) + "%" : "--"}${it.weekly_air_gap ? "⚠" : ""}</td>
            <td style="font-size:10px;">${lukStr}</td>
            <td colspan="2" style="color:#fda4af;font-size:10px;">S: ${it.short_flip || "—"}${invStr}</td>
            <td colspan="2" style="color:#94a3b8;font-size:10px;">${owlStr}</td>
          </tr>`;
        });
      });
      tbody.innerHTML = html || "<tr><td colspan='13' style='text-align:center;padding:20px;color:var(--muted);'>No Focus equities found.</td></tr>";
      document.getElementById("tableCount").textContent = `Focus Prep: ${total} equities`;
    } catch (e) {
      tbody.innerHTML = `<tr><td colspan='13' style='text-align:center;padding:20px;color:var(--neg);'>Focus Prep error: ${e}</td></tr>`;
    }
    return;
  }
  if (theadRow) {
    theadRow.innerHTML = "<th>Symbol</th><th>Price</th><th>1D Chg %</th><th>ATR %</th><th>Proj RVOL</th><th>Near MA / Gap</th><th>Chop%</th><th>W9 Dist</th><th>42D / 3D</th><th>$ Vol (20D)</th><th>Setup / OWL Tags</th><th>Sector</th><th>Theme</th>";
  }
  tbody.innerHTML = "<tr><td colspan='13' style='text-align:center; padding:20px; color:var(--muted);'>Loading watchlist...</td></tr>";
  try {
    const intrParam = useIntradayOverlay ? "1" : "0";
    const res = await fetch(`/api/watchlist/${cat}?scope=${curScope}&intraday=${intrParam}`);
    const d = await res.json();
    if (d.intraday) updateIntradayBadge(d.intraday);
    allRows = d.rows || [];
    if (cat === "strong_rvol") {
      const el = document.getElementById("cnt_rvol");
      if (el) el.textContent = d.count || allRows.length;
    }
    filterTable();
    if (filteredRows.length > 0) {
      inspectSymbol(filteredRows[0].symbol);
    } else if (allRows.length > 0) {
      inspectSymbol(allRows[0].symbol);
    }
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan='10' style='text-align:center; color:var(--neg);'>Error loading: ${e}</td></tr>`;
  }
}

function formatNearestLevel(r, maxAtrDist) {
  const candidates = [];
  if (r.ma_levels) {
    Object.entries(r.ma_levels).forEach(([name, m]) => {
      if (m && m.dist_atr != null) {
        candidates.push({ kind: "ma", label: name, dist: m.dist_atr, signed: m.signed_atr });
      }
    });
  }
  if (r.nearest_gap && r.nearest_gap.dist_atr != null) {
    candidates.push({
      kind: "gap",
      label: r.nearest_gap.label || "Gap",
      dist: r.nearest_gap.dist_atr,
      signed: r.nearest_gap.signed_atr,
      state: r.nearest_gap.state,
      inside: Boolean(r.nearest_gap.inside_zone),
    });
  }
  if (!candidates.length) return "<span style='color:var(--muted);'>--</span>";
  candidates.sort((a, b) => a.dist - b.dist);
  const best = candidates[0];
  const sign = (best.signed != null && best.signed >= 0) ? "+" : "";
  const isNear = best.dist <= maxAtrDist;
  const distTxt = best.inside ? "In Zone" : `${sign}${best.signed.toFixed(2)} ATR`;

  let cls = "";
  let style = "color:var(--muted);";
  if (best.kind === "gap") {
    if (isNear) {
      style = "font-weight:700;";
      if (best.state === "support") style += " color:#4ade80;";
      else if (best.state === "resistance") style += " color:#f87171;";
      else style += " color:#cbd5e1;";
    }
  } else if (isNear) {
    cls = "pos-txt";
    style = "font-weight:700;";
  }
  return `<span class="${cls}" style="${style}">${best.label} (${distTxt})</span>`;
}

function renderTable(rows) {
  const tbody = document.getElementById("tableBody");
  tbody.innerHTML = "";
  const maxAtrDist = parseFloat(document.getElementById("maxAtrDistInput")?.value || "0.10") || 0.10;
  document.getElementById("tableCount").textContent = `Showing ${rows.length} symbols`;

  rows.forEach((r, idx) => {
    const tr = document.createElement("tr");
    if (r.symbol === selectedSym) tr.className = "selected";

    let setupTxt = r.bucket;
    if (r.long_setup) {
      setupTxt = `${r.long_setup.setup_type} (${r.long_setup.compression})`;
    } else if (r.short_setup) {
      setupTxt = r.short_setup.setup_type;
    } else if (r.is_potent) {
      setupTxt = "⚡ Potent Mover";
    } else if (r.is_weekly_leader) {
      setupTxt = `🏆 RS Leader (+${r.roc30}%)`;
    }

    const chg = r.pct_change != null ? r.pct_change : 0;
    const chgClass = chg >= 0 ? "pos-txt" : "neg-txt";
    const chgSign = chg > 0 ? "+" : "";
    const chgTxt = `${chgSign}${chg.toFixed(2)}%`;

    const rvol = r.proj_rvol != null ? Number(r.proj_rvol) : 0;
    const rvolBadges = [];
    if (r.is_hvq) rvolBadges.push("HVQ");
    else if (r.is_hv20) rvolBadges.push("HV20");
    if (r.is_pocket_pivot) rvolBadges.push("PP");
    const rvolBadgeStr = rvolBadges.length ? ` <span style="font-size:9px; color:#fbbf24;">${rvolBadges.join("/")}</span>` : "";
    const rvolCls = rvol >= 1.5 ? "pos-txt" : (rvol >= 1.15 ? "warn-txt" : "");
    const rvolHtml = `<span class="${rvolCls}" style="font-weight:700;">${rvol.toFixed(2)}x</span>${rvolBadgeStr}`;

    const nearHtml = formatNearestLevel(r, maxAtrDist);
    const chopVal = r.chop_uc_rate_20d != null ? `${Number(r.chop_uc_rate_20d).toFixed(0)}%${r.is_choppy ? "⚠" : ""}` : "--";
    const chopCls = r.is_choppy ? "neg-txt" : "";
    const w9Val = r.dist_w9_pct != null ? `${r.dist_w9_pct >= 0 ? "+" : ""}${Number(r.dist_w9_pct).toFixed(1)}%${r.weekly_air_gap ? "⚠" : ""}` : "--";
    const w9Cls = r.weekly_air_gap ? "neg-txt" : "";
    const r42 = r.roc42 != null ? `${r.roc42 >= 0 ? "+" : ""}${Number(r.roc42).toFixed(0)}%` : "--";
    const r3 = r.roc3 != null ? `${r.roc3 >= 0 ? "+" : ""}${Number(r.roc3).toFixed(1)}%` : "--";
    const qpbBadge = r.is_quiet_leader_pb ? ' <span style="color:#4ade80;font-weight:700;" title="CBRS quiet pullback">PB</span>' : '';
    const owlStr = (r.owl_tags || []).length ? ` <span style="font-size:9px;color:#38bdf8;">[${(r.owl_tags || []).slice(0, 2).join("·")}]</span>` : '';
    const sectorTxt = r.sector || "Unassigned";
    const themeTxt = r.theme || "--";
    const liveDot = r.is_intraday ? '<span title="Live Intraday" style="color:#10b981; font-size:9px;">● </span>' : '';

    tr.innerHTML = `
      <td class="sym-col">${liveDot}${r.symbol}</td>
      <td>$${r.close.toFixed(2)}</td>
      <td class="${chgClass}">${chgTxt}</td>
      <td>${r.atr_pct}%</td>
      <td>${rvolHtml}</td>
      <td style="font-size:10px; white-space:nowrap;">${nearHtml}</td>
      <td class="${chopCls}">${chopVal}</td>
      <td class="${w9Cls}">${w9Val}</td>
      <td style="font-size:10px;white-space:nowrap;">${r42}/${r3}${qpbBadge}</td>
      <td>$${r.dollar_vol_m}M</td>
      <td class="accent-txt">${setupTxt}${owlStr}</td>
      <td style="color:#94a3b8; font-weight:600;">${sectorTxt}</td>
      <td style="color:#cbd5e1; font-size:10px;">${themeTxt}</td>
    `;
    tr.onclick = () => {
      document.querySelectorAll("tbody tr").forEach(row => row.classList.remove("selected"));
      tr.classList.add("selected");
      inspectSymbol(r.symbol);
    };
    tbody.appendChild(tr);
  });
}

function filterTable() {
  const q = document.getElementById("filterInput").value.trim().toUpperCase();
  const focusMode = document.getElementById("focusSelect").value;
  const proxMode = document.getElementById("proxSelect")?.value || "all";
  const maxAtrDist = parseFloat(document.getElementById("maxAtrDistInput")?.value || "0.10");
  const minRvolVal = parseFloat(document.getElementById("minRvolInput")?.value || "0") || 0;
  const minAtrVal = parseFloat(document.getElementById("minAtrInput")?.value || "0") || 0;
  const atrThresh = Number.isFinite(maxAtrDist) && maxAtrDist > 0 ? maxAtrDist : 0.10;

  let rows = allRows;
  if (document.getElementById("chkHideChoppy")?.checked) {
    rows = rows.filter(r => !r.is_choppy);
  }
  if (document.getElementById("chkQuietPb")?.checked) {
    rows = rows.filter(r => Boolean(r.is_quiet_leader_pb));
  }
  if (document.getElementById("chkW9Safe")?.checked) {
    rows = rows.filter(r => !r.weekly_air_gap);
  }
  if (minAtrVal > 0) {
    rows = rows.filter(r => (parseFloat(r.atr_pct) || 0) >= minAtrVal);
  }
  if (minRvolVal > 0) {
    rows = rows.filter(r => (parseFloat(r.proj_rvol) || 0) >= minRvolVal);
  }
  if (proxMode !== "all") {
    rows = rows.filter(r => {
      const maLevels = r.ma_levels || {};
      const gByState = r.nearest_gap_by_state || {};
      const anyMaNear = Object.values(maLevels).some(m => m && m.dist_atr != null && m.dist_atr <= atrThresh);
      const gapNear = r.nearest_gap_dist_atr != null && r.nearest_gap_dist_atr <= atrThresh;
      if (proxMode === "ma_or_gap") return anyMaNear || gapNear;
      if (proxMode === "any_ma") return anyMaNear;
      if (proxMode === "gap") return gapNear;
      if (proxMode === "gap_support") return Boolean(gByState.support && gByState.support.dist_atr != null && gByState.support.dist_atr <= atrThresh);
      if (proxMode === "gap_resistance") return Boolean(gByState.resistance && gByState.resistance.dist_atr != null && gByState.resistance.dist_atr <= atrThresh);
      if (proxMode === "gap_unfilled") return Boolean(gByState.untested && gByState.untested.dist_atr != null && gByState.untested.dist_atr <= atrThresh);
      const spec = maLevels[proxMode];
      return Boolean(spec && spec.dist_atr != null && spec.dist_atr <= atrThresh);
    });
  }
  if (focusMode === "prime") {
    if (curTab === "consider_long" || curTab === "consider_short") {
      rows = rows.filter(r => {
        const s = r.long_setup || r.short_setup;
        return s && s.quality_score >= 80;
      }).slice(0, 8);
    } else if (curTab === "potent" || curTab === "weekly_leaders") {
      rows = rows.slice(0, 10);
    } else if (curTab === "strong_rvol") {
      rows = rows.slice(0, 10);
    }
  }
  if (q) {
    rows = rows.filter(r =>
      r.symbol.includes(q) ||
      (r.sector && r.sector.toUpperCase().includes(q)) ||
      (r.theme && r.theme.toUpperCase().includes(q)) ||
      (r.long_setup && r.long_setup.setup_type.toUpperCase().includes(q)) ||
      (r.short_setup && r.short_setup.setup_type.toUpperCase().includes(q))
    );
  }
  filteredRows = rows;
  renderTable(rows);
}

async function inspectSymbol(sym) {
  selectedSym = sym;
  const reqId = ++chartReqSeq;
  document.getElementById("planSym").textContent = sym;
  try {
    const intrParam = useIntradayOverlay ? "1" : "0";
    const res = await fetch(`/api/bars/${sym}?intraday=${intrParam}`);
    const d = await res.json();
    if (reqId !== chartReqSeq) return;
    curBars = d.bars || [];
    curActiveGaps = d.active_gaps || [];

    document.getElementById("planBucket").textContent = d.bucket;
    if (d.bucket === "LEAD") {
      document.getElementById("planBucket").className = "badge badge-bull";
      document.getElementById("planBucketVal").style.color = "var(--pos)";
    } else if (d.bucket === "LAG") {
      document.getElementById("planBucket").className = "badge badge-bear";
      document.getElementById("planBucketVal").style.color = "var(--neg)";
    } else {
      document.getElementById("planBucket").className = "badge badge-mixed";
      document.getElementById("planBucketVal").style.color = "var(--warn)";
    }

    document.getElementById("planSector").textContent = d.sector || "Unassigned";
    document.getElementById("planTheme").textContent = d.theme || "--";
    document.getElementById("planBucketVal").textContent = d.bucket === "LEAD" ? "Stage 2 Lead" : (d.bucket === "LAG" ? "Stage 4 Lag" : "Basing / Chop");

    if (d.long_setup) {
      document.getElementById("planSetupName").textContent = d.long_setup.setup_type;
      document.getElementById("planSetupType").textContent = `${d.long_setup.support_line} (${d.long_setup.compression})`;
    } else if (d.short_setup) {
      document.getElementById("planSetupName").textContent = d.short_setup.setup_type;
      document.getElementById("planSetupType").textContent = d.short_setup.resistance_line || "Short Setup";
    } else {
      document.getElementById("planSetupName").textContent = `${d.bucket} Bucket (No Active Setup)`;
      document.getElementById("planSetupType").textContent = "Trend Baseline";
    }

    const rvolEl = document.getElementById("planRvol");
    if (rvolEl) {
      const rv = d.proj_rvol != null ? Number(d.proj_rvol).toFixed(2) + "x" : "--";
      const tags = [];
      if (d.is_hvq) tags.push("HVQ");
      else if (d.is_hv20) tags.push("HV20");
      if (d.is_pocket_pivot) tags.push("PP");
      rvolEl.textContent = tags.length ? `${rv} (${tags.join("/")})` : rv;
      rvolEl.style.color = (d.proj_rvol >= 1.5) ? "var(--pos)" : "var(--text)";
    }

    const lvlEl = document.getElementById("planNearestLvl");
    if (lvlEl) {
      const parts = [];
      if (d.nearest_ma && d.nearest_ma_dist_atr != null) {
        parts.push(`${d.nearest_ma} (${d.nearest_ma_dist_atr.toFixed(2)} ATR)`);
      }
      if (d.nearest_gap && d.nearest_gap_dist_atr != null) {
        const gTxt = d.nearest_gap.inside_zone ? "In Zone" : `${d.nearest_gap_dist_atr.toFixed(2)} ATR`;
        parts.push(`${d.nearest_gap.label} (${gTxt})`);
      }
      lvlEl.textContent = parts.length ? parts.join(" · ") : "--";
    }

    drawChart(curBars, curActiveGaps);
  } catch (e) {
    console.error("Inspect error:", e);
  }
}

const GAP_ZONE_STYLES = {
  support:    { fill: "rgba(34, 197, 94, 0.16)",  border: "rgba(34, 197, 94, 0.78)",  text: "#4ade80", prefix: "Supp" },
  resistance: { fill: "rgba(239, 68, 68, 0.18)",  border: "rgba(239, 68, 68, 0.80)",  text: "#f87171", prefix: "Res" },
  untested:   { fill: "rgba(148, 163, 184, 0.20)", border: "rgba(203, 213, 225, 0.72)", text: "#cbd5e1", prefix: "Unf" },
};

class DrendelGapPrimitive {
  constructor() {
    this._chart = null;
    this._series = null;
    this._requestUpdate = null;
    this._bars = [];
    this._barMap = {};
    this._dateToIdx = {};
    this._gaps = [];
    this._visible = true;

    const self = this;
    this._boxView = {
      zOrder: () => "bottom",
      renderer: () => ({
        draw: (target) => {
          self._drawBoxes(target);
        },
      }),
    };
    this._labelView = {
      zOrder: () => "top",
      renderer: () => ({
        draw: (target) => {
          self._drawLabels(target);
        },
      }),
    };
  }

  attached({ chart, series, requestUpdate }) {
    this._chart = chart;
    this._series = series;
    this._requestUpdate = requestUpdate;
  }

  detached() {
    this._chart = null;
    this._series = null;
    this._requestUpdate = null;
  }

  setData(bars, gaps, visible = true) {
    this._bars = Array.isArray(bars) ? bars : [];
    this._barMap = {};
    this._dateToIdx = {};
    this._bars.forEach((b, i) => {
      this._barMap[b.date] = b;
      this._dateToIdx[b.date] = i;
    });
    this._gaps = Array.isArray(gaps) ? gaps : [];
    this._visible = Boolean(visible);
    if (this._requestUpdate) this._requestUpdate();
  }

  paneViews() {
    return [this._boxView, this._labelView];
  }

  _computeVisibleBoxes(mediaW, mediaH) {
    if (!this._visible || !this._chart || !this._series || !this._gaps.length || !this._bars.length) {
      return [];
    }
    const ts = this._chart.timeScale();
    const firstDate = this._bars[0].date;
    const boxes = [];

    for (const g of this._gaps) {
      const bot = Number(g.bottom != null ? g.bottom : g.level_price);
      const top = Number(g.top != null ? g.top : g.level_price);
      if (!Number.isFinite(bot) || !Number.isFinite(top)) continue;

      let xRaw = null;
      if (g.day1_date && this._dateToIdx[g.day1_date] != null) {
        xRaw = ts.logicalToCoordinate(this._dateToIdx[g.day1_date]);
      } else if (g.day2_date && this._dateToIdx[g.day2_date] != null) {
        xRaw = ts.logicalToCoordinate(this._dateToIdx[g.day2_date]);
      } else if (g.day2_date && firstDate && g.day2_date < firstDate) {
        xRaw = 0;
      } else {
        continue;
      }
      if (xRaw === null || xRaw >= mediaW) continue;

      const yTopRaw = this._series.priceToCoordinate(top);
      const yBotRaw = this._series.priceToCoordinate(bot);
      if (yTopRaw === null || yBotRaw === null) continue;

      const yMin = Math.min(yTopRaw, yBotRaw);
      const yMax = Math.max(yTopRaw, yBotRaw);
      if (yMax < 0 || yMin > mediaH) continue;

      const xStart = Math.max(0, Math.min(mediaW - 2, xRaw));
      const yTop = Math.max(0, Math.min(mediaH, yMin));
      const yBot = Math.max(0, Math.min(mediaH, yMax));
      const rawH = yBot - yTop;
      const boxH = Math.max(2, rawH);
      const drawY = rawH < 2 ? ((yTop + yBot) / 2 - 1) : yTop;
      const style = GAP_ZONE_STYLES[g.state] || GAP_ZONE_STYLES.untested;

      boxes.push({
        g,
        bot,
        top,
        style,
        xStart,
        xEnd: mediaW,
        drawY,
        boxH,
        midY: drawY + boxH / 2,
        distAtr: Number.isFinite(Number(g.dist_atr)) ? Number(g.dist_atr) : 999,
      });
    }
    return boxes;
  }

  _drawBoxes(target) {
    target.useMediaCoordinateSpace((scope) => {
      const ctx = scope.context;
      const w = scope.mediaSize.width;
      const h = scope.mediaSize.height;
      const boxes = this._computeVisibleBoxes(w, h);
      if (!boxes.length) return;

      for (const b of boxes) {
        ctx.fillStyle = b.style.fill;
        ctx.fillRect(b.xStart, b.drawY, b.xEnd - b.xStart, b.boxH);

        ctx.strokeStyle = b.style.border;
        ctx.lineWidth = 1;
        ctx.setLineDash([]);
        ctx.beginPath();
        ctx.moveTo(b.xStart, b.drawY);
        ctx.lineTo(b.xEnd, b.drawY);
        ctx.moveTo(b.xStart, b.drawY + b.boxH);
        ctx.lineTo(b.xEnd, b.drawY + b.boxH);
        ctx.moveTo(b.xStart, b.drawY);
        ctx.lineTo(b.xStart, b.drawY + b.boxH);
        ctx.stroke();
      }
    });
  }

  _drawLabels(target) {
    target.useMediaCoordinateSpace((scope) => {
      const ctx = scope.context;
      const w = scope.mediaSize.width;
      const h = scope.mediaSize.height;
      const boxes = this._computeVisibleBoxes(w, h);
      if (!boxes.length) return;

      boxes.sort((a, b) => a.distAtr - b.distAtr);
      const lastBar = this._bars[this._bars.length - 1];
      const yLast = (lastBar && this._series) ? this._series.priceToCoordinate(lastBar.close) : null;
      const placedLabelYs = [];
      const xLabelRight = w - 6;

      ctx.font = "9px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";

      for (const b of boxes) {
        if (b.midY < 8 || b.midY > h - 8) continue;
        if (yLast != null && Math.abs(b.midY - yLast) < 10) continue;
        if (placedLabelYs.some((py) => Math.abs(b.midY - py) < 11)) continue;
        placedLabelYs.push(b.midY);

        const priceSpan = Math.abs(b.top - b.bot) < 0.01
          ? `$${b.top.toFixed(2)}`
          : `$${b.bot.toFixed(2)}–$${b.top.toFixed(2)}`;
        ctx.fillStyle = b.style.text;
        ctx.fillText(`${b.style.prefix} ${priceSpan}`, xLabelRight, b.midY);
      }
    });
  }
}

function updateOhlcReadout(bar) {
  const el = document.getElementById("ohlcReadout");
  if (!el) return;
  if (!bar) {
    el.textContent = "--";
    return;
  }
  const chgColor = bar.close >= bar.open ? "#4ade80" : "#f87171";
  const volM = bar.volume != null ? (Number(bar.volume) / 1e6).toFixed(2) + "M" : "--";
  el.innerHTML = `${bar.date} · <span style="color:${chgColor};">O ${Number(bar.open).toFixed(2)} H ${Number(bar.high).toFixed(2)} L ${Number(bar.low).toFixed(2)} C ${Number(bar.close).toFixed(2)}</span> · Vol ${volM}`;
}

function initChart() {
  if (lwcChart) return;
  const el = document.getElementById("candleChart");
  if (!el || typeof LightweightCharts === "undefined") return;

  lwcChart = LightweightCharts.createChart(el, {
    layout: { background: { color: "#0d131f" }, textColor: "#94a3b8", fontSize: 11 },
    grid: {
      vertLines: { color: "rgba(30, 41, 59, 0.45)" },
      horzLines: { color: "rgba(30, 41, 59, 0.45)" },
    },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: "#1e293b", autoScale: true, scaleMargins: { top: 0.08, bottom: 0.22 } },
    timeScale: { borderColor: "#1e293b", rightOffset: MIN_RIGHT_OFFSET, timeVisible: false },
    handleScroll: { mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: true },
    handleScale: {
      axisPressedMouseMove: { time: true, price: true },
      axisDoubleClickReset: { time: true, price: true },
      mouseWheel: true,
      pinch: true,
    },
  });

  candleSeries = lwcChart.addCandlestickSeries({
    upColor: "#10b981",
    downColor: "#ef4444",
    borderUpColor: "#10b981",
    borderDownColor: "#ef4444",
    wickUpColor: "#10b981",
    wickDownColor: "#ef4444",
  });

  volSeries = lwcChart.addHistogramSeries({ priceFormat: { type: "volume" }, priceScaleId: "vol" });
  lwcChart.priceScale("vol").applyOptions({ autoScale: true, scaleMargins: { top: 0.82, bottom: 0 } });

  ema9Series = lwcChart.addLineSeries({ color: "#38bdf8", lineWidth: 1.5, lastValueVisible: false, priceLineVisible: false });
  ema21Series = lwcChart.addLineSeries({ color: "#f97316", lineWidth: 1.5, lastValueVisible: false, priceLineVisible: false });
  ema50Series = lwcChart.addLineSeries({ color: "#10b981", lineWidth: 1.5, lastValueVisible: false, priceLineVisible: false });
  ema150Series = lwcChart.addLineSeries({ color: "#a855f7", lineWidth: 1.5, lastValueVisible: false, priceLineVisible: false });
  w9EmaSeries = lwcChart.addLineSeries({ color: "#c084fc", lineWidth: 2, lineStyle: 2, lastValueVisible: true, priceLineVisible: false, title: "W9 EMA" });

  gapPrimitive = new DrendelGapPrimitive();
  candleSeries.attachPrimitive(gapPrimitive);

  lwcChart.subscribeCrosshairMove((param) => {
    if (!curBars || !curBars.length) return;
    if (param && param.time && gapPrimitive && gapPrimitive._barMap[param.time]) {
      updateOhlcReadout(gapPrimitive._barMap[param.time]);
    } else {
      updateOhlcReadout(curBars[curBars.length - 1]);
    }
  });

  new ResizeObserver(() => {
    if (lwcChart && el.clientWidth > 0 && el.clientHeight > 0) {
      lwcChart.resize(el.clientWidth, el.clientHeight);
    }
  }).observe(el);
}

function setChartRange(barCount) {
  if (!lwcChart || !curBars || !curBars.length) return;
  const nBars = curBars.length;
  if (barCount === "all") {
    lwcChart.timeScale().fitContent();
  } else {
    const cnt = Number(barCount) || 110;
    lwcChart.timeScale().setVisibleLogicalRange({
      from: Math.max(0, nBars - cnt),
      to: nBars - 1 + MIN_RIGHT_OFFSET,
    });
  }
  lwcChart.priceScale("right").applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.22 } });
  lwcChart.priceScale("vol").applyOptions({ autoScale: true, scaleMargins: { top: 0.82, bottom: 0 } });
}

function resetChartZoom() {
  setChartRange(110);
}

function toggleChartGaps(checked) {
  showGapsOnChart = Boolean(checked);
  if (gapPrimitive) {
    gapPrimitive.setData(curBars, curActiveGaps, showGapsOnChart);
  }
}

function drawChart(bars, activeGaps = []) {
  if (!bars || bars.length === 0) return;
  initChart();
  if (!lwcChart || !candleSeries) return;

  const reqSnap = chartReqSeq;
  const savedLR = lwcChart.timeScale().getVisibleLogicalRange();

  const candles = [];
  const vols = [];
  const e9 = [];
  const e21 = [];
  const e50 = [];
  const e150 = [];
  const w9 = [];

  bars.forEach((b) => {
    const t = b.date;
    candles.push({ time: t, open: b.open, high: b.high, low: b.low, close: b.close });
    vols.push({
      time: t,
      value: b.volume || 0,
      color: b.close >= b.open ? "rgba(16, 185, 129, 0.35)" : "rgba(239, 68, 68, 0.35)",
    });
    if (b.ema9 != null) e9.push({ time: t, value: b.ema9 });
    if (b.ema21 != null) e21.push({ time: t, value: b.ema21 });
    if (b.ema50 != null) e50.push({ time: t, value: b.ema50 });
    if (b.ema150 != null) e150.push({ time: t, value: b.ema150 });
    if (b.w_ema9 != null) w9.push({ time: t, value: b.w_ema9 });
  });

  candleSeries.setData(candles);
  volSeries.setData(vols);
  ema9Series.setData(e9);
  ema21Series.setData(e21);
  ema50Series.setData(e50);
  ema150Series.setData(e150);
  if (w9EmaSeries) w9EmaSeries.setData(w9);

  if (gapPrimitive) {
    gapPrimitive.setData(bars, activeGaps, showGapsOnChart);
  }

  const nBars = bars.length;
  if (savedLR && prevBarCount !== null) {
    const span = Math.max(20, savedLR.to - savedLR.from);
    let rightMargin = savedLR.to - (prevBarCount - 1);
    if (rightMargin >= -2) rightMargin = Math.max(rightMargin, MIN_RIGHT_OFFSET);
    const newTo = (nBars - 1) + rightMargin;
    if (newTo < 2) {
      lwcChart.timeScale().setVisibleLogicalRange({ from: Math.max(0, nBars - 110), to: nBars - 1 + MIN_RIGHT_OFFSET });
    } else {
      lwcChart.timeScale().setVisibleLogicalRange({ from: newTo - span, to: newTo });
    }
  } else {
    lwcChart.timeScale().setVisibleLogicalRange({ from: Math.max(0, nBars - 110), to: nBars - 1 + MIN_RIGHT_OFFSET });
  }
  prevBarCount = nBars;

  const resetYAxis = () => {
    if (!lwcChart || reqSnap !== chartReqSeq) return;
    lwcChart.priceScale("right").applyOptions({ autoScale: false });
    lwcChart.priceScale("right").applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.22 } });
    lwcChart.priceScale("vol").applyOptions({ autoScale: false });
    lwcChart.priceScale("vol").applyOptions({ autoScale: true, scaleMargins: { top: 0.82, bottom: 0 } });
  };
  resetYAxis();
  requestAnimationFrame(resetYAxis);

  updateOhlcReadout(bars[bars.length - 1]);
}

function copyCurrentWatchlist() {
  const rows = (filteredRows && filteredRows.length) ? filteredRows : allRows;
  const syms = rows.map(r => r.full_symbol || r.symbol).join(", ");
  navigator.clipboard.writeText(syms);
  alert(`Copied ${rows.length} symbols to clipboard in TradingView format (with exchange)!`);
}

function downloadCurrentWatchlist() {
  window.open(`/api/export/${curTab}?scope=${curScope}`, "_blank");
}

async function refreshPipeline(btnElem) {
  const btn = btnElem || document.querySelector("button[onclick*='refreshPipeline']");
  if (btn) {
    btn.textContent = "Scanning...";
    btn.disabled = true;
  }
  await fetch("/api/refresh");
  await loadSummary();
  await loadWatchlistData(curTab);
  if (btn) {
    btn.textContent = "⚡ Scan & Refresh";
    btn.disabled = false;
  }
}

window.onload = async () => {
  await loadSummary();
  await loadIntradayStatus();
  await loadWatchlistData("consider_long");
  refreshStrongRvolCount();
};

document.addEventListener("keydown", (e) => {
  const modal = document.getElementById("universeModal");
  if (modal && modal.style.display === "flex") return;
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  if (["INPUT", "SELECT", "TEXTAREA"].includes(tag) || e.metaKey || e.ctrlKey || e.altKey) return;
  const rows = Array.from(document.querySelectorAll("#tableBody tr, tbody tr")).filter(tr => tr.offsetParent !== null);
  if (!rows.length) return;
  const curIdx = rows.findIndex(tr => tr.classList.contains("selected"));
  let nextIdx = null;
  if (e.key === "ArrowDown" || e.key === "j" || e.key === " ") {
    nextIdx = curIdx < 0 ? 0 : Math.min(curIdx + 1, rows.length - 1);
  } else if (e.key === "ArrowUp" || e.key === "k") {
    nextIdx = curIdx < 0 ? 0 : Math.max(curIdx - 1, 0);
  } else if (e.key === "Home") {
    nextIdx = 0;
  } else if (e.key === "End") {
    nextIdx = rows.length - 1;
  }
  if (nextIdx !== null) {
    e.preventDefault();
    if (nextIdx !== curIdx || curIdx < 0) {
      rows[nextIdx].scrollIntoView({ block: "nearest" });
      rows[nextIdx].click();
    }
  }
});

// ==============================================================================
// UNIVERSE & STAGING MANAGER JAVASCRIPT
// ==============================================================================
let curModalTab = "active";
let activeUniverseRows = [];
let stagingUniverseRows = [];
let modalBucketFilter = "ALL";

async function openUniverseModal() {
  document.getElementById("universeModal").style.display = "flex";
  await reloadModalData();
}

function closeUniverseModal() {
  document.getElementById("universeModal").style.display = "none";
}

async function reloadModalData() {
  try {
    const [actRes, stgRes] = await Promise.all([
      fetch("/api/universe/active").then(r => r.json()),
      fetch("/api/universe/staging").then(r => r.json()),
    ]);
    activeUniverseRows = actRes.rows || [];
    stagingUniverseRows = stgRes.rows || [];
    document.getElementById("activeCount").textContent = activeUniverseRows.length;
    document.getElementById("stagingCount").textContent = stagingUniverseRows.length;
    const stgBadge = document.getElementById("stagingBadge");
    if (stgBadge) stgBadge.textContent = stagingUniverseRows.length;
    filterModalTable();
  } catch (e) {
    console.error("Modal load error:", e);
  }
}

function switchModalTab(tab) {
  curModalTab = tab;
  document.getElementById("modalTabActive").classList.toggle("active", tab === "active");
  document.getElementById("modalTabStaging").classList.toggle("active", tab === "staging");
  document.getElementById("activeFilterButtons").style.display = tab === "active" ? "flex" : "none";
  document.getElementById("activeActionButtons").style.display = tab === "active" ? "flex" : "none";
  document.getElementById("stagingActionButtons").style.display = tab === "staging" ? "flex" : "none";
  filterModalTable();
}

function setModalBucket(b, btn) {
  modalBucketFilter = b;
  document.querySelectorAll(".filter-chip").forEach(c => c.classList.remove("active"));
  if (btn) btn.classList.add("active");
  filterModalTable();
}

function filterModalTable() {
  const q = (document.getElementById("modalSearch").value || "").toUpperCase().trim();
  if (curModalTab === "active") {
    let rows = activeUniverseRows;
    if (modalBucketFilter !== "ALL") {
      rows = rows.filter(r => r.bucket === modalBucketFilter);
    }
    if (q) {
      rows = rows.filter(r =>
        r.symbol.includes(q) ||
        (r.sector && r.sector.toUpperCase().includes(q)) ||
        (r.theme && r.theme.toUpperCase().includes(q))
      );
    }
    renderActiveTable(rows);
  } else {
    let rows = stagingUniverseRows;
    if (q) {
      rows = rows.filter(r =>
        r.symbol.includes(q) ||
        (r.sector && r.sector.toUpperCase().includes(q)) ||
        (r.theme && r.theme.toUpperCase().includes(q)) ||
        (r.scan_type && r.scan_type.toUpperCase().includes(q))
      );
    }
    renderStagingTable(rows);
  }
}

function renderActiveTable(rows) {
  const thead = document.getElementById("modalThead");
  const tbody = document.getElementById("modalTbody");
  thead.innerHTML = `
    <tr>
      <th style="width:30px;"><input type="checkbox" onchange="toggleSelectAllModal(this, 'activeCheck')"></th>
      <th>Symbol</th>
      <th>Price</th>
      <th>1D %</th>
      <th>Bucket</th>
      <th>ATR %</th>
      <th>$ Vol (20D)</th>
      <th>30D RS</th>
      <th>Sector / Theme</th>
      <th>Origin</th>
      <th style="text-align:right;">Action</th>
    </tr>
  `;
  tbody.innerHTML = "";
  if (rows.length === 0) {
    tbody.innerHTML = "<tr><td colspan='11' style='text-align:center; padding:20px; color:var(--muted);'>No active tickers match filter</td></tr>";
    return;
  }
  rows.forEach(r => {
    const tr = document.createElement("tr");
    const bColor = r.bucket === "LEAD" ? "var(--pos)" : (r.bucket === "LAG" ? "var(--neg)" : "var(--warn)");
    const chg = r.pct_change || 0;
    const chgClass = chg >= 0 ? "pos-txt" : "neg-txt";
    const chgTxt = `${chg > 0 ? "+" : ""}${chg.toFixed(2)}%`;
    tr.innerHTML = `
      <td><input type="checkbox" class="activeCheck" value="${r.symbol}"></td>
      <td class="sym-col">${r.symbol}</td>
      <td>$${(r.close || 0).toFixed(2)}</td>
      <td class="${chgClass}">${chgTxt}</td>
      <td><span style="color:${bColor}; font-weight:700;">${r.bucket}</span></td>
      <td>${(r.atr_pct || 0).toFixed(2)}%</td>
      <td>$${(r.dollar_vol_m || 0).toFixed(1)}M</td>
      <td>${(r.roc30 || 0).toFixed(1)}%</td>
      <td style="color:#94a3b8; font-size:10px;">${r.sector || "Unassigned"} <span style="color:#64748b;">(${r.theme || "--"})</span></td>
      <td style="color:#cbd5e1; font-size:10px;">${r.reason || "HISTORICAL"}</td>
      <td style="text-align:right;">
        <button class="btn-prune" onclick="pruneSingle('${r.symbol}')">✕ Prune</button>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

function renderStagingTable(rows) {
  const thead = document.getElementById("modalThead");
  const tbody = document.getElementById("modalTbody");
  thead.innerHTML = `
    <tr>
      <th style="width:30px;"><input type="checkbox" onchange="toggleSelectAllModal(this, 'stagingCheck')"></th>
      <th>Symbol</th>
      <th>Price</th>
      <th>Bucket</th>
      <th>Scan Origin</th>
      <th>Seen</th>
      <th>1D %</th>
      <th>30D RS</th>
      <th>ATR %</th>
      <th>$ Vol (20D)</th>
      <th>Sector / Theme</th>
      <th style="text-align:right;">Actions</th>
    </tr>
  `;
  tbody.innerHTML = "";
  if (rows.length === 0) {
    tbody.innerHTML = "<tr><td colspan='12' style='text-align:center; padding:20px; color:var(--muted);'>No recent discoveries in staging window</td></tr>";
    return;
  }
  rows.forEach(r => {
    const tr = document.createElement("tr");
    const bColor = r.bucket === "LEAD" ? "var(--pos)" : (r.bucket === "LAG" ? "var(--neg)" : "var(--warn)");
    const scanBadge = r.scan_type === "POTENT" ? "⚡ Potent Mover" : "🏆 Weekly Leader";
    const sAgo = r.sessions_ago != null ? parseInt(r.sessions_ago, 10) : 0;
    const seenAgeTxt = sAgo === 0 ? "Today" : `${sAgo}d ago`;
    const seenTxt = r.last_seen_date ? `${r.last_seen_date} (${seenAgeTxt})` : seenAgeTxt;
    const chg = r.pct_change || 0;
    const chgClass = chg >= 0 ? "pos-txt" : "neg-txt";
    const chgTxt = `${chg > 0 ? "+" : ""}${chg.toFixed(2)}%`;
    tr.innerHTML = `
      <td><input type="checkbox" class="stagingCheck" value="${r.symbol}"></td>
      <td class="sym-col">${r.symbol}</td>
      <td>$${(r.close || 0).toFixed(2)}</td>
      <td><span style="color:${bColor}; font-weight:700;">${r.bucket || "MEDIOCRE"}</span></td>
      <td class="accent-txt">${scanBadge}</td>
      <td style="color:#cbd5e1; font-size:10px; white-space:nowrap;">${seenTxt}</td>
      <td class="${chgClass}">${chgTxt}</td>
      <td>${(r.roc30 || 0).toFixed(1)}%</td>
      <td>${(r.atr_pct || 0).toFixed(2)}%</td>
      <td>$${(r.dollar_vol_m || 0).toFixed(1)}M</td>
      <td style="color:#94a3b8; font-size:10px;">${r.sector || "Unassigned"} <span style="color:#64748b;">(${r.theme || "--"})</span></td>
      <td style="text-align:right; white-space:nowrap;">
        <button class="btn-merge" onclick="mergeSingle('${r.symbol}')">✓ Keep</button>
        <button class="btn-discard" onclick="discardSingle('${r.symbol}')" style="margin-left:4px;">✕ Prune</button>
      </td>
    `;
    tbody.appendChild(tr);
  });
}

function toggleSelectAllModal(masterCheck, clsName) {
  document.querySelectorAll(`.${clsName}`).forEach(cb => cb.checked = masterCheck.checked);
}

async function pruneSingle(sym) {
  if (!confirm(`Prune ${sym} from active Martin Luk universe?`)) return;
  await postPrune([sym]);
}

async function pruneSelectedActive() {
  const syms = Array.from(document.querySelectorAll(".activeCheck:checked")).map(cb => cb.value);
  if (syms.length === 0) { alert("Please select at least one ticker to prune."); return; }
  if (!confirm(`Prune ${syms.length} selected tickers from active universe?`)) return;
  await postPrune(syms);
}

async function postPrune(syms) {
  try {
    const res = await fetch("/api/universe/prune", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbols: syms })
    });
    const d = await res.json();
    if (d.status === "ok") {
      await reloadModalData();
      await loadSummary();
      await loadWatchlistData(curTab);
    }
  } catch (e) {
    alert("Prune error: " + e);
  }
}

async function mergeSingle(sym) {
  await postMerge([sym]);
}

async function mergeSelectedStaging() {
  const syms = Array.from(document.querySelectorAll(".stagingCheck:checked")).map(cb => cb.value);
  if (syms.length === 0) { alert("Please select at least one staging ticker to merge."); return; }
  await postMerge(syms);
}

async function postMerge(syms) {
  try {
    const res = await fetch("/api/universe/merge", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbols: syms })
    });
    const d = await res.json();
    if (d.status === "ok") {
      await reloadModalData();
      await loadSummary();
      await loadWatchlistData(curTab);
    }
  } catch (e) {
    alert("Merge error: " + e);
  }
}

async function discardSingle(sym) {
  await postDiscard([sym]);
}

async function discardSelectedStaging() {
  const syms = Array.from(document.querySelectorAll(".stagingCheck:checked")).map(cb => cb.value);
  if (syms.length === 0) { alert("Please select at least one staging ticker to discard."); return; }
  await postDiscard(syms);
}

async function postDiscard(syms) {
  try {
    const res = await fetch("/api/universe/discard_staging", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symbols: syms })
    });
    const d = await res.json();
    if (d.status === "ok") {
      await reloadModalData();
      await loadSummary();
      await loadWatchlistData(curTab);
    }
  } catch (e) {
    alert("Discard error: " + e);
  }
}
</script>

<!-- MODAL HTML -->
<div id="universeModal" class="modal-backdrop" style="display:none;" onclick="if(event.target===this)closeUniverseModal()">
  <div class="modal-card">
    <div class="modal-header">
      <div style="display:flex; align-items:center; gap:16px;">
        <h2 style="font-size:14px; font-weight:700; color:#fff;">⚙️ Martin Luk Universe &amp; Staging Manager</h2>
        <div class="modal-tabs">
          <button id="modalTabActive" class="modal-tab-btn active" onclick="switchModalTab('active')">Active Universe (<span id="activeCount">0</span>)</button>
          <button id="modalTabStaging" class="modal-tab-btn" onclick="switchModalTab('staging')">Recent Discoveries (<span id="stagingCount">0</span>)</button>
        </div>
      </div>
      <button class="btn" onclick="closeUniverseModal()">✕ Close</button>
    </div>
    
    <div class="modal-controls">
      <div style="display:flex; align-items:center; gap:10px;">
        <input type="text" id="modalSearch" class="filter-input" placeholder="Search symbol, sector, theme..." onkeyup="filterModalTable()" style="width:240px;">
        <div id="activeFilterButtons" style="display:flex; gap:6px; align-items:center;">
          <span style="color:var(--muted); font-size:10px;">Bucket:</span>
          <button class="filter-chip active" onclick="setModalBucket('ALL', this)">All</button>
          <button class="filter-chip" onclick="setModalBucket('LEAD', this)">Lead</button>
          <button class="filter-chip" onclick="setModalBucket('MEDIOCRE', this)">Mediocre</button>
          <button class="filter-chip" onclick="setModalBucket('LAG', this)">Lag</button>
        </div>
      </div>

      <div id="activeActionButtons" style="display:flex; gap:8px;">
        <button class="btn btn-prune" onclick="pruneSelectedActive()">✕ Prune Selected</button>
      </div>

      <div id="stagingActionButtons" style="display:none; gap:8px;">
        <button class="btn btn-merge" onclick="mergeSelectedStaging()">➕ Merge Selected into Universe</button>
        <button class="btn btn-discard" onclick="discardSelectedStaging()">✕ Discard Selected</button>
      </div>
    </div>

    <div class="modal-body">
      <table style="width:100%; border-collapse:collapse;">
        <thead id="modalThead"></thead>
        <tbody id="modalTbody"></tbody>
      </table>
    </div>
  </div>
</div>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


if __name__ == "__main__":
    print(f"[*] Starting Martin Luk Studio on port {PORT} (http://127.0.0.1:{PORT})...")
    app.run(host="0.0.0.0", port=PORT, debug=False)
