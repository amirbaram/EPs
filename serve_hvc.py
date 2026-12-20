#!/usr/bin/env python3
"""serve_hvc.py — Intraday & EOD High Volume Close (HVC) Long Web Studio (Port 8797).

Pure yfinance + local datastore (`data/bars/`) studio powered by `hvc_screener.py` (no Tiingo):
- Loads the latest snapshot immediately on boot and supports live yfinance scans + historical
  date replays with live phase/batch progress telemetry.
- Interactive Hot Theme/Sector Peer Cluster filtering + Tier/Archetype/HV/Entry filters.
- LightweightCharts v4.1.3 Daily 1D (with live forming candle spliced on top, EMAs/SMAs,
  blue HVQ/HV1 volume highlights, and HVC/Stop levels) + Intraday 5m (with Running VWAP).
- Full Trade Dossier & 1-Click TradingView Watchlist Export (grouped by Theme, Tier, or Flat).
"""
from __future__ import annotations

import argparse
import base64
import calendar
import datetime as dt
import hmac
import json
import math
import os
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    import datastore
except ImportError:
    datastore = None  # type: ignore[assignment]

try:
    import hvc_screener as hs
except ImportError:
    hs = None  # type: ignore[assignment]

PORT = int(os.environ.get("PORT", 8797))
ET_TZ = hs.ET_TZ if hs is not None else ZoneInfo("America/New_York")

app = Flask(__name__)


class SafeJSONProvider(DefaultJSONProvider):
    """Sanitizes NaN and Infinity to None (null) for RFC 8259 compliance."""

    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            if isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            if isinstance(o, list):
                return [sanitize(v) for v in o]
            if isinstance(o, (np.floating, np.integer, np.bool_)):
                return o.item()
            if isinstance(o, (dt.date, dt.datetime)):
                return o.isoformat()
            return o

        return super().dumps(sanitize(obj), **kwargs)


app.json = SafeJSONProvider(app)

_REPORT_LOCK = threading.Lock()
_REPORT: dict[str, Any] | None = None

_SCAN_LOCK = threading.Lock()
_SCAN_STATE: dict[str, Any] = {
    "running": False,
    "mode": None,
    "phase": "idle",
    "pct": 0.0,
    "message": "Idle",
    "started_at": None,
    "elapsed_sec": 0.0,
    "error": None,
    "last_completed_at": None,
}

_INTRADAY_5M_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_5M_TTL_SEC = 60.0
_DAILY_1D_CACHE: dict[str, tuple[float, pd.DataFrame]] = {}
_CACHE_1D_TTL_SEC = 1200.0


def _get_snapshot_json_path() -> Path:
    env_p = os.environ.get("HVC_SNAPSHOT_PATH", "").strip()
    if env_p:
        return Path(env_p)
    if hs is not None:
        return hs.SNAPSHOT_JSON
    return ROOT / "data" / "simulations" / "hvc_eod_snapshot.json"


def _is_read_only() -> bool:
    if hs is None:
        return True
    return os.environ.get("HVC_READ_ONLY", "").strip().lower() in ("1", "true", "yes", "on")


def _configure_yf_safe() -> None:
    if datastore is not None:
        datastore.configure_yfinance_safe()
        return
    try:
        import yfinance as yf

        cache_dir = Path(tempfile.gettempdir()) / "hvc_yf_tz_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        yf.set_tz_cache_location(str(cache_dir))
    except Exception:
        pass


def _extract_ticker_frame(data: pd.DataFrame, yf_sym: str, batch_len: int) -> pd.DataFrame | None:
    if hs is not None:
        return hs._extract_ticker_frame(data, yf_sym, batch_len)
    if data is None or data.empty:
        return None
    if not isinstance(data.columns, pd.MultiIndex):
        return data if batch_len == 1 else None
    lvl0 = set(data.columns.get_level_values(0))
    if yf_sym in lvl0:
        return data[yf_sym]
    lvl1 = set(data.columns.get_level_values(1))
    if yf_sym in lvl1:
        return data.xs(yf_sym, axis=1, level=1)
    return None


def _normalize_yf_cols(sub: pd.DataFrame) -> pd.DataFrame:
    if hs is not None:
        return hs._normalize_yf_cols(sub)
    out = sub.copy()
    out.columns = [str(c).lower() for c in out.columns]
    return out


def _compute_intraday_tape_metrics(df_5m: pd.DataFrame, session_date: dt.date) -> dict[str, Any] | None:
    if hs is not None:
        return hs.compute_intraday_tape_metrics(df_5m, session_date)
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


def _load_snapshot_from_disk() -> dict[str, Any] | None:
    snap_path = _get_snapshot_json_path()
    if hs is not None and not os.environ.get("HVC_SNAPSHOT_PATH", "").strip():
        return hs.load_latest_snapshot()
    if not snap_path.exists():
        return None
    try:
        data = json.loads(snap_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _save_snapshot_json_to_disk(report: dict[str, Any]) -> Path:
    snap_path = _get_snapshot_json_path()
    snap_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = snap_path.with_name(f"{snap_path.stem}.{uuid.uuid4().hex[:8]}.tmp.json")
    try:
        tmp_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        os.replace(tmp_path, snap_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return snap_path


def get_report() -> dict[str, Any] | None:
    """Return the active HVC report, lazily loading the latest saved snapshot if needed."""
    global _REPORT
    with _REPORT_LOCK:
        if _REPORT is None:
            _REPORT = _load_snapshot_from_disk()
        return _REPORT


def set_report(report: dict[str, Any] | None) -> None:
    """Replace the in-memory HVC report safely."""
    global _REPORT
    with _REPORT_LOCK:
        _REPORT = report


def _snapshot_scan_state() -> dict[str, Any]:
    with _SCAN_LOCK:
        st = dict(_SCAN_STATE)
        if st.get("running") and st.get("started_at"):
            st["elapsed_sec"] = round(time.time() - float(st["started_at"]), 1)
        return st


def _filter_hits(hits: list[dict[str, Any]], args: Any) -> list[dict[str, Any]]:
    tier = (args.get("tier") or "all").strip()
    archetype = (args.get("archetype") or "all").strip()
    hv = (args.get("hv") or "all").strip()
    entry = (args.get("entry") or "all").strip()
    theme = (args.get("theme") or "all").strip()
    peer_cluster_only = (args.get("peer_cluster_only") or "false").lower() == "true"
    exclude_extended = (args.get("exclude_extended") or "false").lower() == "true"
    exclude_loose = (args.get("exclude_loose") or "false").lower() == "true"
    exclude_front_loaded = (args.get("exclude_front_loaded") or "false").lower() == "true"
    min_score_raw = args.get("min_score")
    min_score = float(min_score_raw) if min_score_raw not in (None, "") else None
    min_price_raw = args.get("min_price")
    min_price = float(min_price_raw) if min_price_raw not in (None, "") else None
    min_chg_raw = args.get("min_chg_pct")
    min_chg_pct = float(min_chg_raw) if min_chg_raw not in (None, "") else None
    min_rvol_raw = args.get("min_proj_rvol")
    min_proj_rvol = float(min_rvol_raw) if min_rvol_raw not in (None, "") else None
    max_ext50_raw = args.get("max_ext50_atr")
    max_ext50_atr = float(max_ext50_raw) if max_ext50_raw not in (None, "") else None
    stage2_only = (args.get("stage2_only") or "false").lower() == "true"
    search = (args.get("search") or "").strip().lower()
    sort_by = (args.get("sort_by") or "score").strip()
    asc = (args.get("asc") or "false").lower() == "true"

    out: list[dict[str, Any]] = []
    for raw in hits:
        r = dict(raw)
        exch = r.get("exchange") or "NASDAQ"
        r["full_symbol"] = f"{exch}:{r['symbol']}"

        t_val = str(r.get("tier") or "")
        st_val = str(r.get("status") or "")
        if tier == "qualified" and st_val != "QUALIFIED":
            continue
        elif tier == "AB" and t_val not in ("A", "B"):
            continue
        elif tier in ("A", "B", "C", "WATCH") and t_val != tier:
            continue

        if archetype != "all" and str(r.get("archetype") or "") != archetype:
            continue

        hv_tag = str(r.get("hv_tag") or "--")
        if hv == "hvq_plus" and hv_tag not in ("HVE", "HV1", "HVQ"):
            continue
        if hv == "hv20_pp" and hv_tag not in ("HVE", "HV1", "HVQ", "HV20", "PP"):
            continue

        e_style = str(r.get("entry_style") or "")
        if entry == "eod" and "EOD Starter" not in e_style:
            continue
        if entry == "delayed_bo" and "Delayed BO" not in e_style:
            continue
        if entry == "retest" and "Retest" not in e_style:
            continue

        if theme != "all":
            th_low = theme.lower()
            hay = " | ".join([
                str(r.get("peer_group") or ""),
                str(r.get("theme") or ""),
                str(r.get("sector") or ""),
            ]).lower()
            if th_low not in hay:
                continue

        flags_str = str(r.get("flags") or "")
        if peer_cluster_only and "PEER_CLUSTER" not in flags_str:
            continue
        if exclude_extended and "EXTENDED" in flags_str:
            continue
        if exclude_loose and "LOOSE_BASE" in flags_str:
            continue
        if exclude_front_loaded and "FRONT_LOADED" in flags_str:
            continue

        if min_score is not None and float(r.get("score") or 0.0) < min_score:
            continue
        if min_price is not None and float(r.get("price") or 0.0) < min_price:
            continue
        if min_chg_pct is not None and float(r.get("chg_pct") or 0.0) < min_chg_pct:
            continue
        if min_proj_rvol is not None and float(r.get("proj_rvol") or 0.0) < min_proj_rvol:
            continue
        if max_ext50_atr is not None and r.get("ext50_atr") is not None and float(r["ext50_atr"]) > max_ext50_atr:
            continue
        if stage2_only and not bool(r.get("stage2", False)):
            continue

        if search:
            hay = " ".join([
                str(r.get("symbol") or ""),
                str(r.get("sector") or ""),
                str(r.get("theme") or ""),
                str(r.get("peer_group") or ""),
                str(r.get("archetype") or ""),
            ]).lower()
            if search not in hay:
                continue

        out.append(r)

    tier_rank = {"A": 0, "B": 1, "C": 2, "WATCH": 3}

    def _sort_key(item: dict[str, Any]):
        if sort_by == "symbol":
            return (0, str(item.get("symbol") or ""))
        if sort_by == "tier":
            v = tier_rank.get(str(item.get("tier") or "WATCH"), 9)
            return (0, v if asc else -v)
        val = item.get(sort_by)
        if val is None or (isinstance(val, float) and not math.isfinite(val)):
            return (1, 0.0)
        if isinstance(val, str):
            return (0, val)
        return (0, float(val))

    if sort_by == "symbol":
        out.sort(key=_sort_key, reverse=not asc)
    elif sort_by == "tier":
        out.sort(key=lambda x: (tier_rank.get(str(x.get("tier") or "WATCH"), 9), -float(x.get("score") or 0)))
        if not asc:
            out.reverse()
    else:
        # Put None values at bottom regardless of sort direction
        non_null = [x for x in out if x.get(sort_by) is not None]
        nulls = [x for x in out if x.get(sort_by) is None]
        non_null.sort(key=_sort_key, reverse=not asc)
        out = non_null + nulls

    return out


def _find_hit(symbol: str) -> tuple[dict[str, Any] | None, str | None]:
    rep = get_report()
    if not rep:
        return None, None
    sym_u = symbol.upper()
    s_date = rep.get("session_date")
    for h in rep.get("hits", []):
        if str(h.get("symbol", "")).upper() == sym_u:
            return dict(h), s_date
    return None, s_date


def _run_scan_worker(params: dict[str, Any]) -> None:
    def _progress_cb(info: dict[str, Any]) -> None:
        with _SCAN_LOCK:
            _SCAN_STATE["phase"] = info.get("phase", _SCAN_STATE["phase"])
            _SCAN_STATE["pct"] = info.get("pct", _SCAN_STATE["pct"])
            _SCAN_STATE["message"] = info.get("message", _SCAN_STATE["message"])
            if _SCAN_STATE.get("started_at"):
                _SCAN_STATE["elapsed_sec"] = round(time.time() - float(_SCAN_STATE["started_at"]), 1)

    try:
        mode = params.get("mode") or "live"
        if mode == "offline":
            target_d = dt.date.fromisoformat(str(params["offline_date"]))
            rep = hs.run_offline_scan(
                target_date=target_d,
                min_price=float(params.get("min_price", 2.0)),
                min_dvol_m=float(params.get("min_dvol", 15.0)),
                min_rvol=float(params.get("min_rvol", 1.5)),
                min_dcr=float(params.get("min_dcr", 0.70)),
                min_chg_pct=float(params.get("min_chg", 0.0)),
                include_developing=bool(params.get("include_developing", True)),
                allow_gap_down_reversal=bool(params.get("allow_gap_down_reversal", False)),
                progress_cb=_progress_cb,
            )
        else:
            rep = hs.run_live_scan(
                min_price=float(params.get("min_price", 2.0)),
                min_dvol_m=float(params.get("min_dvol", 15.0)),
                min_rvol=float(params.get("min_rvol", 1.5)),
                min_dcr=float(params.get("min_dcr", 0.70)),
                min_chg_pct=float(params.get("min_chg", 0.0)),
                include_developing=bool(params.get("include_developing", True)),
                fetch_5m=bool(params.get("fetch_5m", False)),
                allow_gap_down_reversal=bool(params.get("allow_gap_down_reversal", False)),
                progress_cb=_progress_cb,
            )
            hs.save_snapshot(rep)
            push_url = os.environ.get("HVC_PUSH_URL", "").strip()
            upload_tok = os.environ.get("HVC_UPLOAD_TOKEN", "").strip()
            if push_url and upload_tok:
                try:
                    hs.push_snapshot(rep, push_url, upload_tok)
                except Exception:
                    pass

        set_report(rep)
        with _SCAN_LOCK:
            _SCAN_STATE["running"] = False
            _SCAN_STATE["phase"] = "done"
            _SCAN_STATE["pct"] = 100.0
            _SCAN_STATE["message"] = (
                f"Done: {rep['funnel']['qualified']} qualified, {rep['funnel']['developing']} developing"
            )
            _SCAN_STATE["error"] = None
            _SCAN_STATE["last_completed_at"] = dt.datetime.now(ET_TZ).strftime("%H:%M:%S ET")
            if _SCAN_STATE.get("started_at"):
                _SCAN_STATE["elapsed_sec"] = round(time.time() - float(_SCAN_STATE["started_at"]), 1)
    except Exception as exc:
        with _SCAN_LOCK:
            _SCAN_STATE["running"] = False
            _SCAN_STATE["phase"] = "error"
            _SCAN_STATE["error"] = str(exc)
            _SCAN_STATE["message"] = f"Scan failed: {exc}"
            if _SCAN_STATE.get("started_at"):
                _SCAN_STATE["elapsed_sec"] = round(time.time() - float(_SCAN_STATE["started_at"]), 1)


@app.before_request
def _enforce_optional_basic_auth():
    if request.path in ("/healthz", "/api/snapshot/upload"):
        return None
    expected_pw = os.environ.get("HVC_ACCESS_PASSWORD", "").strip()
    if not expected_pw:
        return None
    expected_user = os.environ.get("HVC_ACCESS_USER", "").strip()
    auth_hdr = request.headers.get("Authorization", "")
    if auth_hdr.startswith("Basic "):
        try:
            raw = base64.b64decode(auth_hdr[6:].strip()).decode("utf-8", errors="ignore")
            user, _, pw = raw.partition(":")
            user_ok = (not expected_user) or hmac.compare_digest(user, expected_user)
            if user_ok and hmac.compare_digest(pw, expected_pw):
                return None
        except Exception:
            pass
    return Response(
        "Authentication required",
        401,
        {"WWW-Authenticate": 'Basic realm="EOD HVC Studio"'},
    )


@app.route("/healthz")
def healthz():
    return jsonify({
        "ok": True,
        "has_snapshot": bool(get_report()),
        "read_only": _is_read_only(),
    })


@app.route("/api/reload_dataset", methods=["GET", "POST", "OPTIONS"])
def api_reload_dataset():
    set_report(None)
    _INTRADAY_5M_CACHE.clear()
    _DAILY_1D_CACHE.clear()
    rep = get_report()
    return jsonify({
        "status": "reloaded",
        "service": "HVC Long Studio",
        "port": PORT,
        "has_snapshot": bool(rep),
    })


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE, port=PORT, read_only=_is_read_only())


@app.route("/api/snapshot")
def api_snapshot():
    rep = get_report()
    if not rep:
        return jsonify({
            "has_snapshot": False,
            "mode": None,
            "now_et": None,
            "session_date": None,
            "elapsed_vol_frac_breakout": None,
            "elapsed_vol_frac_gap": None,
            "spy": {},
            "funnel": {},
            "hot_clusters": [],
            "elapsed_sec": 0,
            "count": 0,
            "total_hits": 0,
            "results": [],
        })

    all_hits = rep.get("hits", [])
    filtered = _filter_hits(all_hits, request.args)
    return jsonify({
        "has_snapshot": True,
        "mode": rep.get("mode"),
        "now_et": rep.get("now_et"),
        "session_date": rep.get("session_date"),
        "elapsed_vol_frac_breakout": rep.get("elapsed_vol_frac_breakout"),
        "elapsed_vol_frac_gap": rep.get("elapsed_vol_frac_gap"),
        "spy": rep.get("spy") or {},
        "funnel": rep.get("funnel") or {},
        "hot_clusters": rep.get("hot_clusters") or [],
        "elapsed_sec": rep.get("elapsed_sec"),
        "count": len(filtered),
        "total_hits": len(all_hits),
        "results": filtered,
    })


@app.route("/api/snapshot/upload", methods=["POST"])
def api_snapshot_upload():
    expected_tok = os.environ.get("HVC_UPLOAD_TOKEN", "").strip()
    if not expected_tok:
        return jsonify({"error": "Snapshot upload is not configured (HVC_UPLOAD_TOKEN unset)."}), 503

    auth_hdr = request.headers.get("Authorization", "").strip()
    if auth_hdr.lower().startswith("bearer "):
        supplied_tok = auth_hdr[7:].strip()
    else:
        supplied_tok = request.headers.get("X-Upload-Token", "").strip()
    if not supplied_tok or not hmac.compare_digest(supplied_tok, expected_tok):
        return jsonify({"error": "Unauthorized snapshot upload token."}), 401

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("hits"), list) or not payload.get("session_date"):
        return jsonify({"error": "Invalid snapshot payload: expected JSON object with 'session_date' and list 'hits'."}), 400

    _save_snapshot_json_to_disk(payload)
    _INTRADAY_5M_CACHE.clear()
    _DAILY_1D_CACHE.clear()
    set_report(payload)
    return jsonify({
        "ok": True,
        "session_date": payload.get("session_date"),
        "total_hits": len(payload["hits"]),
    })


@app.route("/api/scan/status")
def api_scan_status():
    return jsonify(_snapshot_scan_state())


@app.route("/api/scan/start", methods=["POST"])
def api_scan_start():
    if _is_read_only():
        return jsonify({"error": "Read-only viewer mode: live scanning is disabled on this instance."}), 403
    payload = request.get_json(silent=True) or {}
    mode = str(payload.get("mode") or "live").strip().lower()
    if mode not in ("live", "offline"):
        return jsonify({"error": f"Invalid mode: {mode}"}), 400
    if mode == "offline" and not payload.get("offline_date"):
        return jsonify({"error": "offline_date is required for offline mode"}), 400

    with _SCAN_LOCK:
        if _SCAN_STATE["running"]:
            return jsonify({"status": "already_running", "scan": dict(_SCAN_STATE)}), 409
        _SCAN_STATE.update({
            "running": True,
            "mode": mode,
            "phase": "starting",
            "pct": 2.0,
            "message": "Initializing scan...",
            "started_at": time.time(),
            "elapsed_sec": 0.0,
            "error": None,
        })

    params = {
        "mode": mode,
        "offline_date": payload.get("offline_date"),
        "min_price": float(payload.get("min_price", 2.0)),
        "min_dvol": float(payload.get("min_dvol", 15.0)),
        "min_rvol": float(payload.get("min_rvol", 1.5)),
        "min_dcr": float(payload.get("min_dcr", 0.70)),
        "min_chg": float(payload.get("min_chg", 0.0)),
        "include_developing": bool(payload.get("include_developing", True)),
        "fetch_5m": bool(payload.get("fetch_5m", False)),
        "allow_gap_down_reversal": bool(payload.get("allow_gap_down_reversal", False)),
    }
    t = threading.Thread(target=_run_scan_worker, args=(params,), daemon=True)
    t.start()
    return jsonify({"status": "started", "scan": _snapshot_scan_state()}), 202


def _load_daily_bars_for_chart(clean_sym: str, hit: dict[str, Any] | None) -> pd.DataFrame | None:
    if datastore is not None:
        df = datastore.load_bars(clean_sym)
        if df is not None and not df.empty:
            return df

    yf_sym = (hit or {}).get("yf_symbol") or clean_sym.replace(".", "-")
    now_ts = time.time()
    cached = _DAILY_1D_CACHE.get(yf_sym)
    if cached and (now_ts - cached[0]) < _CACHE_1D_TTL_SEC:
        return cached[1].copy()

    import yfinance as yf

    _configure_yf_safe()
    try:
        raw = yf.download(
            tickers=yf_sym,
            period="1y",
            interval="1d",
            group_by="ticker",
            auto_adjust=False,
            threads=False,
            progress=False,
            prepost=False,
        )
    except Exception:
        return None
    sub = _extract_ticker_frame(raw, yf_sym, 1) if raw is not None else None
    if sub is None or sub.empty:
        return None
    sub = _normalize_yf_cols(sub).sort_index().dropna(subset=["open", "high", "low", "close", "volume"])
    if sub.empty:
        return None
    idx = pd.to_datetime(sub.index)
    if idx.tz is not None:
        idx = idx.tz_convert(ET_TZ).tz_localize(None)
    sub.index = idx
    _DAILY_1D_CACHE[yf_sym] = (now_ts, sub.copy())
    return sub


def _build_1d_chart_payload(clean_sym: str, hit: dict[str, Any] | None, session_date: str | None) -> dict[str, Any] | None:
    df = _load_daily_bars_for_chart(clean_sym, hit)
    if df is None or df.empty:
        return None
    df = df.sort_index().copy()
    df.index = pd.to_datetime(df.index)

    # Splice or replace today's live forming candle if snapshot has it
    live_spliced = False
    if hit is not None and session_date:
        try:
            sess_ts = pd.Timestamp(session_date)
            live_row = pd.DataFrame(
                {
                    "open": [float(hit["open"])],
                    "high": [float(hit["high"])],
                    "low": [float(hit["low"])],
                    "close": [float(hit["price"])],
                    "volume": [float(hit["cum_vol"])],
                },
                index=[sess_ts],
            )
            # Drop matching date row if present so LightweightCharts never sees duplicate timestamps
            df = df[df.index.date != sess_ts.date()]
            df = pd.concat([df, live_row]).sort_index()
            live_spliced = True
        except Exception:
            pass

    df_win = df.tail(260).copy()
    c = df_win["close"].astype(float)
    v = df_win["volume"].astype(float)

    ema10 = c.ewm(span=10, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    sma50 = c.rolling(50).mean()
    sma200 = c.rolling(200).mean()
    vol_avg50 = v.rolling(50).mean().shift(1)
    vmax63_prev = v.rolling(63).max().shift(1)

    candles = []
    volumes = []
    vol_avg_pts = []
    ema10_pts = []
    ema20_pts = []
    sma50_pts = []
    sma200_pts = []

    for idx_dt, row in df_win.iterrows():
        t_str = idx_dt.strftime("%Y-%m-%d")
        o_v = float(row["open"])
        h_v = float(row["high"])
        l_v = float(row["low"])
        c_v = float(row["close"])
        vol_v = float(row["volume"])
        candles.append({"time": t_str, "open": o_v, "high": h_v, "low": l_v, "close": c_v})

        vm63 = vmax63_prev.loc[idx_dt]
        is_hvq = pd.notna(vm63) and vol_v > float(vm63) and c_v >= o_v
        if is_hvq:
            v_col = "rgba(59, 130, 246, 0.88)"
        elif c_v >= o_v:
            v_col = "rgba(16, 185, 129, 0.45)"
        else:
            v_col = "rgba(239, 68, 68, 0.45)"
        volumes.append({"time": t_str, "value": vol_v, "color": v_col})

        va = vol_avg50.loc[idx_dt]
        if pd.notna(va):
            vol_avg_pts.append({"time": t_str, "value": round(float(va), 0)})
        ema10_pts.append({"time": t_str, "value": round(float(ema10.loc[idx_dt]), 2)})
        ema20_pts.append({"time": t_str, "value": round(float(ema20.loc[idx_dt]), 2)})
        s50 = sma50.loc[idx_dt]
        if pd.notna(s50):
            sma50_pts.append({"time": t_str, "value": round(float(s50), 2)})
        s200 = sma200.loc[idx_dt]
        if pd.notna(s200):
            sma200_pts.append({"time": t_str, "value": round(float(s200), 2)})

    hi252 = float(df["high"].tail(min(len(df), 252)).max())
    prev_close = float(hit["prev_close"]) if hit and hit.get("prev_close") else (
        float(c.iloc[-2]) if len(c) >= 2 else float(c.iloc[-1])
    )
    levels = {
        "hvc_level": float(hit["price"]) if hit else float(c.iloc[-1]),
        "stop_px": float(hit["stop_px"]) if hit and hit.get("stop_px") else None,
        "prev_close": round(prev_close, 2),
        "hi252": round(hi252, 2),
    }

    exch = (hit or {}).get("exchange") or "NASDAQ"
    return {
        "symbol": clean_sym,
        "exchange": exch,
        "tf": "1d",
        "live_spliced": live_spliced,
        "session_date": session_date,
        "candles": candles,
        "volumes": volumes,
        "vol_avg50": vol_avg_pts,
        "ema10": ema10_pts,
        "ema20": ema20_pts,
        "sma50": sma50_pts,
        "sma200": sma200_pts,
        "vwap": [],
        "levels": levels,
        "hit": hit,
    }


def _enrich_hit_with_intraday(hit: dict[str, Any] | None, tape: dict[str, Any] | None) -> dict[str, Any] | None:
    if hit is None or tape is None:
        return hit
    enriched = dict(hit)
    enriched["vwap"] = round(float(tape["vwap"]), 2)
    enriched["last_vs_vwap_pct"] = round(float(tape["last_vs_vwap_pct"]), 2)
    enriched["above_vwap_pct"] = round(float(tape["above_vwap_pct"]) * 100.0, 1)
    enriched["pm_new_high"] = tape.get("pm_new_high")
    enriched["late_vol_ratio"] = round(float(tape["late_vol_ratio"]), 2)
    return enriched


def _build_5m_chart_payload(clean_sym: str, hit: dict[str, Any] | None, session_date: str | None) -> dict[str, Any]:
    import yfinance as yf

    now_ts = time.time()
    yf_sym = (hit or {}).get("yf_symbol") or clean_sym.replace(".", "-")
    cache_key = f"{yf_sym}:{session_date or 'latest'}"
    cached = _INTRADAY_5M_CACHE.get(cache_key)
    if cached and (now_ts - cached[0]) < _CACHE_5M_TTL_SEC:
        payload = dict(cached[1])
        payload["hit"] = _enrich_hit_with_intraday(hit, payload.get("intraday_metrics"))
        return payload

    _configure_yf_safe()
    df_5m = None
    try:
        df_5m = yf.download(
            tickers=yf_sym,
            period="1d",
            interval="5m",
            group_by="ticker",
            auto_adjust=False,
            threads=False,
            progress=False,
            prepost=False,
        )
    except Exception:
        df_5m = None

    sub = _extract_ticker_frame(df_5m, yf_sym, 1) if df_5m is not None else None
    note = None
    candles: list[dict[str, Any]] = []
    volumes: list[dict[str, Any]] = []
    vwap_pts: list[dict[str, Any]] = []
    intraday_metrics: dict[str, Any] | None = None

    if sub is not None and not sub.empty:
        sub = _normalize_yf_cols(sub).sort_index().dropna(subset=["open", "high", "low", "close", "volume"])
        idx = pd.to_datetime(sub.index)
        if idx.tz is not None:
            idx = idx.tz_convert(ET_TZ).tz_localize(None)
        sub.index = idx

        target_d = dt.date.fromisoformat(session_date) if session_date else sub.index[-1].date()
        mins = sub.index.hour * 60 + sub.index.minute
        rth = sub.loc[(sub.index.date == target_d) & (mins >= 9 * 60 + 30) & (mins < 16 * 60)]

        if rth.empty:
            note = f"No live 5m RTH bars available for {target_d.isoformat()}"
        else:
            rth = rth[~rth.index.duplicated(keep="last")].sort_index()
            intraday_metrics = _compute_intraday_tape_metrics(sub, target_d)
            tp = ((rth["high"] + rth["low"] + rth["close"]) / 3.0).to_numpy(dtype=float)
            vol = rth["volume"].to_numpy(dtype=float)
            cum_vp = np.nancumsum(tp * vol)
            cum_v = np.nancumsum(vol)
            run_vwap = np.where(cum_v > 0, cum_vp / cum_v, np.nan)

            for i, (ts, row) in enumerate(rth.iterrows()):
                # Shift ET wall-clock into epoch seconds so LightweightCharts axis labels match ET hours
                t_sec = int(calendar.timegm(ts.timetuple()))
                o_v = float(row["open"])
                c_v = float(row["close"])
                candles.append({
                    "time": t_sec,
                    "open": o_v,
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": c_v,
                })
                volumes.append({
                    "time": t_sec,
                    "value": float(row["volume"]),
                    "color": "rgba(16, 185, 129, 0.5)" if c_v >= o_v else "rgba(239, 68, 68, 0.5)",
                })
                if math.isfinite(run_vwap[i]):
                    vwap_pts.append({"time": t_sec, "value": round(float(run_vwap[i]), 2)})
    else:
        note = "No live 5m bars available for this session"

    levels = {
        "hvc_level": float(hit["price"]) if hit else None,
        "stop_px": float(hit["stop_px"]) if hit and hit.get("stop_px") else None,
        "prev_close": float(hit["prev_close"]) if hit and hit.get("prev_close") else None,
        "hi252": None,
    }
    enriched_hit = _enrich_hit_with_intraday(hit, intraday_metrics)
    payload = {
        "symbol": clean_sym,
        "exchange": (hit or {}).get("exchange") or "NASDAQ",
        "tf": "5m",
        "live_spliced": False,
        "session_date": session_date,
        "candles": candles,
        "volumes": volumes,
        "vol_avg50": [],
        "ema10": [],
        "ema20": [],
        "sma50": [],
        "sma200": [],
        "vwap": vwap_pts,
        "levels": levels,
        "intraday_metrics": intraday_metrics,
        "note": note,
        "hit": enriched_hit,
    }
    _INTRADAY_5M_CACHE[cache_key] = (now_ts, payload)
    return payload


@app.route("/api/chart/<symbol>")
def api_chart(symbol: str):
    clean_sym = symbol.split(":")[-1].strip().upper()
    tf = (request.args.get("tf") or "1d").strip().lower()
    hit, session_date = _find_hit(clean_sym)

    if tf == "5m":
        return jsonify(_build_5m_chart_payload(clean_sym, hit, session_date))

    payload = _build_1d_chart_payload(clean_sym, hit, session_date)
    if payload is None:
        return jsonify({"error": f"No daily bar data found for {clean_sym}"}), 404
    return jsonify(payload)


def _format_tv_watchlist(
    rows: list[dict[str, Any]],
    fmt: str = "grouped_theme",
    include_exchange: bool = True,
    session_date: str | None = None,
) -> str:
    def _sym_str(r: dict[str, Any]) -> str:
        exch = r.get("exchange") or "NASDAQ"
        return f"{exch}:{r['symbol']}" if include_exchange else str(r["symbol"])

    if fmt == "flat":
        return ", ".join(_sym_str(r) for r in rows)

    date_lbl = session_date or dt.date.today().isoformat()
    if fmt == "grouped_tier":
        groups: dict[str, list[str]] = {}
        for r in rows:
            t_lbl = f"Tier {r.get('tier') or 'WATCH'}"
            groups.setdefault(t_lbl, []).append(_sym_str(r))
        order = ["Tier A", "Tier B", "Tier C", "Tier WATCH"]
        lines = [f"### EOD HVC Longs ({date_lbl})"]
        for k in order:
            if k in groups:
                lines.append(f"### {k} ({len(groups[k])})")
                lines.extend(groups[k])
        return "\n".join(lines)

    # Default: grouped_theme
    groups_th: dict[str, list[str]] = {}
    for r in rows:
        pg = str(r.get("peer_group") or "").strip()
        th = str(r.get("theme") or "").strip()
        sec = str(r.get("sector") or "").strip()
        if pg and pg != "--":
            grp = pg
        elif th and th != "--":
            grp = th.split(",")[0].strip()
        elif sec and sec not in ("Unassigned", "--"):
            grp = sec
        else:
            grp = "General / Other"
        groups_th.setdefault(grp, []).append(_sym_str(r))

    sorted_keys = sorted(
        groups_th.keys(),
        key=lambda g: (1 if g.startswith("General") else 0, -len(groups_th[g]), g),
    )
    lines = [f"### EOD HVC Longs by Theme ({date_lbl})"]
    for g in sorted_keys:
        lines.append(f"### {g} ({len(groups_th[g])})")
        lines.extend(groups_th[g])
    return "\n".join(lines)


@app.route("/api/export/tradingview")
def api_export_tradingview():
    rep = get_report() or {"hits": [], "session_date": dt.date.today().isoformat()}
    filtered = _filter_hits(rep.get("hits", []), request.args)
    limit = request.args.get("limit", type=int)
    if limit is not None and limit > 0:
        filtered = filtered[:limit]

    fmt = (request.args.get("format") or "grouped_theme").strip().lower()
    include_exchange = (request.args.get("include_exchange") or "1").strip() not in ("0", "false", "no")
    session_date = rep.get("session_date") or dt.date.today().isoformat()
    text = _format_tv_watchlist(
        filtered,
        fmt=fmt,
        include_exchange=include_exchange,
        session_date=session_date,
    )
    return Response(
        text,
        mimetype="text/plain",
        headers={"Content-Disposition": f"attachment; filename=hvc_long_tv_{session_date}.txt"},
    )


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>EOD HVC Long Studio | Port {{ port }}</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg-dark: #090d16;
  --bg-card: #111827;
  --bg-subtle: #162032;
  --bg-hover: #1e293b;
  --border: #1f293d;
  --text-main: #f1f5f9;
  --text-muted: #94a3b8;
  --text-dim: #64748b;
  --accent-blue: #3b82f6;
  --accent-cyan: #06b6d4;
  --accent-green: #10b981;
  --accent-amber: #f59e0b;
  --accent-red: #ef4444;
  --accent-purple: #a855f7;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  background: var(--bg-dark);
  color: var(--text-main);
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  font-size: 12.5px;
}
header {
  min-height: 48px;
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 14px;
  gap: 10px;
  flex-shrink: 0;
  flex-wrap: wrap;
}
.brand { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 14.5px; letter-spacing: -0.02em; }
.port-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10.5px;
  background: rgba(59,130,246,0.15);
  color: #60a5fa;
  border: 1px solid rgba(59,130,246,0.35);
  padding: 2px 7px;
  border-radius: 10px;
}
.meta-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  color: var(--text-muted);
  padding: 3px 8px;
  border-radius: 6px;
}
.meta-pill.green { color: #34d399; border-color: rgba(16,185,129,0.35); background: rgba(16,185,129,0.1); }
.meta-pill.red { color: #f87171; border-color: rgba(239,68,68,0.35); background: rgba(239,68,68,0.1); }
.header-actions { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.btn {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  color: var(--text-main);
  padding: 5px 10px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 5px;
  transition: all 0.12s ease;
}
.btn:hover { background: var(--bg-hover); border-color: #334155; }
.btn-primary { background: #2563eb; border-color: #3b82f6; color: #fff; font-weight: 600; }
.btn-primary:hover { background: #1d4ed8; }
.btn-tv { background: rgba(6,182,212,0.12); border-color: rgba(6,182,212,0.4); color: #38bdf8; font-weight: 600; }
.btn-tv:hover { background: rgba(6,182,212,0.22); }
.btn:disabled { opacity: 0.5; cursor: not-allowed; }
.date-input {
  background: var(--bg-dark);
  border: 1px solid var(--border);
  color: var(--text-main);
  padding: 4px 7px;
  border-radius: 6px;
  font-size: 11.5px;
  font-family: 'JetBrains Mono', monospace;
}

/* Progress Banner */
#scan-banner {
  display: none;
  background: #0f1b2e;
  border-bottom: 1px solid rgba(59,130,246,0.35);
  padding: 6px 14px;
  align-items: center;
  gap: 12px;
  flex-shrink: 0;
}
#scan-banner.active { display: flex; }
.progress-track { flex: 1; height: 6px; background: #1e293b; border-radius: 4px; overflow: hidden; }
.progress-fill { height: 100%; width: 0%; background: linear-gradient(90deg, #3b82f6, #06b6d4); transition: width 0.25s ease; }
.progress-text { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #93c5fd; min-width: 260px; }

/* Scan Params Bar */
#scan-params-bar {
  background: #0d1526;
  border-bottom: 1px solid var(--border);
  padding: 5px 14px;
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  flex-shrink: 0;
  font-size: 11.5px;
}
.param-lbl { display: inline-flex; align-items: center; gap: 5px; color: var(--text-muted); }
.param-inp {
  background: var(--bg-dark);
  border: 1px solid var(--border);
  color: var(--text-main);
  padding: 3px 6px;
  border-radius: 5px;
  font-size: 11.5px;
  font-family: 'JetBrains Mono', monospace;
  width: 60px;
}

/* Clusters Ribbon */
#clusters-bar {
  background: #0d1320;
  border-bottom: 1px solid var(--border);
  padding: 6px 14px;
  display: flex;
  align-items: center;
  gap: 6px;
  overflow-x: auto;
  flex-shrink: 0;
}
.clusters-label { font-size: 11px; font-weight: 600; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.04em; white-space: nowrap; margin-right: 4px; }
.cluster-chip {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  color: var(--text-muted);
  padding: 3px 9px;
  border-radius: 12px;
  font-size: 11px;
  cursor: pointer;
  white-space: nowrap;
  display: inline-flex;
  align-items: center;
  gap: 5px;
}
.cluster-chip:hover { border-color: #3b82f6; color: var(--text-main); }
.cluster-chip.active { background: rgba(59,130,246,0.2); border-color: #3b82f6; color: #fff; font-weight: 600; }

/* Filter Bar */
#filter-bar {
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  padding: 6px 14px;
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
  flex-shrink: 0;
}
.seg-group { display: inline-flex; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; }
.seg-btn {
  background: var(--bg-dark);
  border: none;
  border-right: 1px solid var(--border);
  color: var(--text-muted);
  padding: 4px 9px;
  font-size: 11.5px;
  cursor: pointer;
  font-weight: 500;
}
.seg-btn:last-child { border-right: none; }
.seg-btn.active { background: #2563eb; color: #fff; font-weight: 600; }
.ctrl {
  background: var(--bg-dark);
  border: 1px solid var(--border);
  color: var(--text-main);
  padding: 4px 7px;
  border-radius: 6px;
  font-size: 11.5px;
}
.chk-label { display: inline-flex; align-items: center; gap: 4px; color: var(--text-muted); font-size: 11.5px; cursor: pointer; }

/* Main 2-pane Workspace */
.workspace { flex: 1; display: flex; min-height: 0; overflow: hidden; }
.left-pane {
  width: 47%;
  min-width: 440px;
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  background: var(--bg-dark);
}
.table-wrap { flex: 1; overflow: auto; }
table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  padding: 7px 6px;
  text-align: right;
  color: var(--text-muted);
  font-weight: 600;
  cursor: pointer;
  user-select: none;
  white-space: nowrap;
}
thead th.left { text-align: left; }
thead th:hover { color: #fff; }
tbody tr { border-bottom: 1px solid rgba(31,41,61,0.6); cursor: pointer; }
tbody tr:hover { background: var(--bg-hover); }
tbody tr.selected { background: rgba(59,130,246,0.18); box-shadow: inset 3px 0 0 #3b82f6; }
tbody td { padding: 6px 6px; text-align: right; font-family: 'JetBrains Mono', monospace; white-space: nowrap; }
tbody td.left { text-align: left; font-family: 'Inter', sans-serif; }
.sym-cell { font-family: 'JetBrains Mono', monospace !important; font-weight: 700; color: #f8fafc; }
.tier-badge { display: inline-block; padding: 1px 6px; border-radius: 4px; font-weight: 700; font-size: 10.5px; font-family: 'JetBrains Mono', monospace; }
.tier-A { background: rgba(16,185,129,0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.45); }
.tier-B { background: rgba(59,130,246,0.2); color: #60a5fa; border: 1px solid rgba(59,130,246,0.45); }
.tier-C { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
.tier-WATCH { background: rgba(148,163,184,0.15); color: #94a3b8; border: 1px solid rgba(148,163,184,0.3); }
.pos { color: #34d399; }
.neg { color: #f87171; }
.hv-pill { padding: 1px 5px; border-radius: 4px; font-size: 10px; font-weight: 700; }
.hv-HVE, .hv-HV1 { background: rgba(168,85,247,0.22); color: #c084fc; }
.hv-HVQ { background: rgba(59,130,246,0.22); color: #60a5fa; }
.hv-HV20, .hv-PP { background: rgba(6,182,212,0.18); color: #22d3ee; }

/* Right Pane */
.right-pane { flex: 1; display: flex; flex-direction: column; min-width: 0; background: var(--bg-dark); }
.chart-header {
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  padding: 7px 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  flex-wrap: wrap;
}
.chart-title { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 14px; }
.chart-controls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.ov-btn {
  background: var(--bg-dark);
  border: 1px solid var(--border);
  color: var(--text-dim);
  padding: 3px 7px;
  border-radius: 5px;
  font-size: 11px;
  font-family: 'JetBrains Mono', monospace;
  cursor: pointer;
}
.ov-btn.active { color: #f8fafc; border-color: #3b82f6; background: rgba(59,130,246,0.16); }
#chart-box { flex: 1; min-height: 290px; position: relative; }
#chart-note {
  position: absolute;
  top: 12px;
  left: 14px;
  z-index: 4;
  background: rgba(17,24,39,0.9);
  border: 1px solid var(--border);
  padding: 5px 10px;
  border-radius: 6px;
  color: #fbbf24;
  font-size: 11.5px;
  display: none;
}

/* Info & Trade Dossier */
.dossier {
  background: var(--bg-card);
  border-top: 1px solid var(--border);
  padding: 10px 14px;
  max-height: 240px;
  overflow-y: auto;
  flex-shrink: 0;
}
.plan-strip {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  padding-bottom: 8px;
  margin-bottom: 8px;
  border-bottom: 1px solid var(--border);
}
.plan-pill {
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 4px 9px;
  font-size: 11.5px;
}
.plan-pill b { color: #f8fafc; font-family: 'JetBrains Mono', monospace; }
.dossier-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(125px, 1fr));
  gap: 6px;
}
.metric-box {
  background: var(--bg-dark);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 8px;
}
.metric-lbl { font-size: 10px; color: var(--text-dim); text-transform: uppercase; letter-spacing: 0.03em; }
.metric-val { font-family: 'JetBrains Mono', monospace; font-size: 12px; font-weight: 600; margin-top: 2px; }
.peer-bar { margin-top: 8px; font-size: 11.5px; color: var(--text-muted); }

/* Modal */
.modal-overlay {
  position: fixed; inset: 0; background: rgba(0,0,0,0.68); z-index: 50;
  display: none; align-items: center; justify-content: center;
}
.modal-overlay.open { display: flex; }
.modal-card {
  width: min(640px, 94vw);
  background: var(--bg-card);
  border: 1px solid #334155;
  border-radius: 10px;
  overflow: hidden;
  box-shadow: 0 20px 50px rgba(0,0,0,0.55);
}
.modal-head {
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-weight: 700;
}
.modal-body { padding: 14px 16px; display: flex; flex-direction: column; gap: 10px; }
.modal-row { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
#tv-preview {
  width: 100%;
  height: 230px;
  background: var(--bg-dark);
  border: 1px solid var(--border);
  border-radius: 6px;
  color: #e2e8f0;
  font-family: 'JetBrains Mono', monospace;
  font-size: 12px;
  padding: 10px;
  resize: vertical;
}
.modal-foot {
  padding: 10px 16px;
  border-top: 1px solid var(--border);
  display: flex;
  justify-content: flex-end;
  gap: 8px;
}
</style>
</head>
<body>

<header>
  <div class="brand">
    <span>⚡ EOD HVC Long Studio</span>
    {% if read_only %}
    <span class="port-pill">VIEWER</span>
    {% else %}
    <span class="port-pill">PORT {{ port }}</span>
    {% endif %}
    <span class="meta-pill" id="pill-spy">SPY --</span>
    <span class="meta-pill" id="pill-session">Session --</span>
    <span class="meta-pill" id="pill-count">0 hits</span>
  </div>
  <div class="header-actions">
    {% if not read_only %}
    <button class="btn btn-primary" id="btn-scan-live" onclick="startScan('live')">⚡ Scan Live</button>
    <input type="date" id="inp-replay-date" class="date-input" title="Historical offline replay date"/>
    <button class="btn" id="btn-replay" onclick="startScan('offline')">📅 Replay</button>
    {% endif %}
    <button class="btn" onclick="copyTradingViewQuick()">📋 Copy TV</button>
    <button class="btn btn-tv" onclick="openTVModal()">📺 Export TradingView</button>
  </div>
</header>

{% if not read_only %}
<div id="scan-banner">
  <span class="progress-text" id="scan-msg">Scanning...</span>
  <div class="progress-track"><div class="progress-fill" id="scan-fill"></div></div>
  <span class="meta-pill" id="scan-elapsed">0.0s</span>
</div>

<div id="scan-params-bar">
  <span class="clusters-label">Scan Settings:</span>
  <label class="param-lbl">Min Price ($) <input class="param-inp" id="sp-price" type="number" min="1" step="1" value="2"/></label>
  <label class="param-lbl">Min $Vol ($M) <input class="param-inp" id="sp-dvol" type="number" min="1" step="5" value="15"/></label>
  <label class="param-lbl">Min ProjRV <input class="param-inp" id="sp-rvol" type="number" min="1.0" max="10" step="0.1" value="1.5"/></label>
  <label class="param-lbl">Min Chg% <input class="param-inp" id="sp-chg" type="number" min="0" max="30" step="0.5" value="0.0"/></label>
  <label class="param-lbl">Min DCR <input class="param-inp" id="sp-dcr" type="number" min="0.4" max="1.0" step="0.02" value="0.70"/></label>
  <label class="chk-label" title="Include gap-down stocks that reverse intraday into green body >= Min Chg% and close near highs"><input type="checkbox" id="sp-gap-rev"/> Gap-Down Reversals</label>
  <label class="chk-label" title="Unchecked by default for fast daily-only scans; 5m bars still load on demand when clicking Intraday 5m"><input type="checkbox" id="sp-fetch-5m"/> Fetch 5m Tape in Scan (slower)</label>
</div>
{% endif %}

<div id="clusters-bar">
  <span class="clusters-label">Hot Peer Clusters:</span>
  <span style="color:var(--text-dim); font-size:11px;">Loading...</span>
</div>

<div id="filter-bar">
  <div class="seg-group" id="tier-group">
    <button class="seg-btn active" data-tier="all" onclick="setTier('all')">All</button>
    <button class="seg-btn" data-tier="qualified" onclick="setTier('qualified')">Qualified</button>
    <button class="seg-btn" data-tier="A" onclick="setTier('A')">Tier A</button>
    <button class="seg-btn" data-tier="AB" onclick="setTier('AB')">A+B</button>
    <button class="seg-btn" data-tier="WATCH" onclick="setTier('WATCH')">WATCH</button>
  </div>
  <select class="ctrl" id="sel-arch" onchange="loadSnapshot()">
    <option value="all">All Archetypes</option>
    <option value="Stage2 Fresh Breakout">Stage2 Fresh Breakout</option>
    <option value="Cluster Reclaim HVC">Cluster Reclaim HVC</option>
    <option value="EP / Gap HVC">EP / Gap HVC</option>
    <option value="Stage2 Momentum HVC">Stage2 Momentum HVC</option>
    <option value="Base Turn / Reclaim">Base Turn / Reclaim</option>
  </select>
  <select class="ctrl" id="sel-hv" onchange="loadSnapshot()">
    <option value="all">All Vol Tags</option>
    <option value="hvq_plus">HVQ / HV1 / HVE</option>
    <option value="hv20_pp">HV20 / PP / HVQ+</option>
  </select>
  <select class="ctrl" id="sel-entry" onchange="loadSnapshot()">
    <option value="all">All Entries</option>
    <option value="eod">EOD Starter</option>
    <option value="delayed_bo">Day+1 Delayed BO</option>
    <option value="retest">Day+1 BO / Retest</option>
  </select>
  <input class="ctrl" id="inp-min-score" type="number" min="0" max="100" step="5" placeholder="Min Scr" style="width:68px;" oninput="loadSnapshot()"/>
  <input class="ctrl" id="f-min-price" type="number" min="0" step="1" placeholder="Min $" style="width:62px;" oninput="loadSnapshot()"/>
  <input class="ctrl" id="f-min-chg" type="number" min="-10" step="0.5" placeholder="Chg%" style="width:60px;" oninput="loadSnapshot()"/>
  <input class="ctrl" id="f-min-rvol" type="number" min="0" step="0.2" placeholder="RVx" style="width:58px;" oninput="loadSnapshot()"/>
  <input class="ctrl" id="f-max-ext50" type="number" step="0.5" placeholder="Max Ext50" title="Max live ATR multiples above 50 SMA (e.g. 4.0)" style="width:82px;" oninput="loadSnapshot()"/>
  <input class="ctrl" id="inp-search" type="text" placeholder="Search ticker / theme..." style="width:140px;" oninput="loadSnapshot()"/>
  <label class="chk-label"><input type="checkbox" id="chk-stage2" onchange="loadSnapshot()"/> Stage 2 Only</label>
  <label class="chk-label"><input type="checkbox" id="chk-peer" onchange="loadSnapshot()"/> Peer Cluster</label>
  <label class="chk-label"><input type="checkbox" id="chk-no-ext" onchange="loadSnapshot()"/> No Extended</label>
  <label class="chk-label"><input type="checkbox" id="chk-no-loose" onchange="loadSnapshot()"/> No Loose</label>
  <label class="chk-label"><input type="checkbox" id="chk-no-front" onchange="loadSnapshot()"/> No Front-Loaded</label>
</div>

<div class="workspace">
  <div class="left-pane">
    <div class="table-wrap" id="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="left" onclick="setSort('tier')">Tier</th>
            <th onclick="setSort('score')">Scr</th>
            <th class="left" onclick="setSort('symbol')">Sym</th>
            <th onclick="setSort('price')">Price</th>
            <th onclick="setSort('chg_pct')">Chg%</th>
            <th onclick="setSort('gap_pct')">Gap%</th>
            <th onclick="setSort('dcr')">DCR</th>
            <th onclick="setSort('proj_rvol')">ProjRV</th>
            <th class="left" onclick="setSort('hv_tag')">HV</th>
            <th onclick="setSort('ext50_atr')" title="Live ATR multiples from 50 SMA">Ext50</th>
            <th onclick="setSort('rs_score')">RS</th>
            <th onclick="setSort('last_vs_vwap_pct')">VWAP%</th>
            <th class="left" onclick="setSort('peer_strong_count')">Peers</th>
          </tr>
        </thead>
        <tbody id="hits-tbody"></tbody>
      </table>
    </div>
  </div>

  <div class="right-pane">
    <div class="chart-header">
      <div class="chart-title">
        <span id="ch-sym">Select a ticker</span>
        <span class="meta-pill" id="ch-px">--</span>
        <span id="ch-chg" style="font-family:'JetBrains Mono',monospace;"></span>
      </div>
      <div class="chart-controls">
        <div class="seg-group">
          <button class="seg-btn active" id="tf-1d" onclick="setTimeframe('1d')">Daily 1D</button>
          <button class="seg-btn" id="tf-5m" onclick="setTimeframe('5m')">Intraday 5m</button>
        </div>
        <button class="ov-btn active" id="ov-ema10" onclick="toggleOverlay('ema10')">10E</button>
        <button class="ov-btn active" id="ov-ema20" onclick="toggleOverlay('ema20')">20E</button>
        <button class="ov-btn active" id="ov-sma50" onclick="toggleOverlay('sma50')">50S</button>
        <button class="ov-btn active" id="ov-sma200" onclick="toggleOverlay('sma200')">200S</button>
        <button class="ov-btn active" id="ov-levels" onclick="toggleOverlay('levels')">Levels</button>
        <a class="btn" id="btn-open-tv" href="https://www.tradingview.com/chart/" target="_blank" rel="noopener noreferrer" style="text-decoration:none;">Open TV ↗</a>
      </div>
    </div>
    <div id="chart-box">
      <div id="chart-note"></div>
    </div>
    <div class="dossier" id="dossier">
      <div style="color:var(--text-dim);">Click any row (or use ArrowUp / ArrowDown) to inspect chart, levels, and peer cluster context.</div>
    </div>
  </div>
</div>

<!-- TradingView Export Modal -->
<div class="modal-overlay" id="tv-modal" onclick="if(event.target===this) closeTVModal()">
  <div class="modal-card">
    <div class="modal-head">
      <span>📺 Export to TradingView Watchlist</span>
      <button class="btn" onclick="closeTVModal()">✕</button>
    </div>
    <div class="modal-body">
      <div class="modal-row">
        <label style="color:var(--text-muted);">Format:
          <select class="ctrl" id="tv-fmt" onchange="refreshTVPreview()">
            <option value="grouped_theme">Grouped by Theme (###)</option>
            <option value="grouped_tier">Grouped by Tier (###)</option>
            <option value="flat">Flat Comma-Separated</option>
          </select>
        </label>
        <label style="color:var(--text-muted);">Limit:
          <input class="ctrl" id="tv-limit" type="number" min="1" max="500" placeholder="All" style="width:72px;" oninput="refreshTVPreview()"/>
        </label>
        <button class="btn" onclick="document.getElementById('tv-limit').value=''; refreshTVPreview()">All</button>
        <label class="chk-label"><input type="checkbox" id="tv-exch" checked onchange="refreshTVPreview()"/> Exchange Prefix (NASDAQ:PANW)</label>
      </div>
      <textarea id="tv-preview" spellcheck="false"></textarea>
    </div>
    <div class="modal-foot">
      <button class="btn" onclick="copyTVModalText()">📋 Copy to Clipboard</button>
      <button class="btn btn-primary" onclick="downloadTVFile()">⬇️ Download .txt</button>
    </div>
  </div>
</div>

<script>
let currentResults = [];
let selectedSymbol = null;
let currentTier = 'all';
let currentTheme = 'all';
let currentSort = 'score';
let currentAsc = false;
let currentTf = '1d';
let lastChartTf = null;
let pollTimer = null;

const overlays = { ema10: true, ema20: true, sma50: true, sma200: true, levels: true };
let chart = null;
let candleSeries = null;
let volSeries = null;
let lineSeries = {};
let priceLines = [];

function buildFilterParams() {
  const p = new URLSearchParams();
  p.set('tier', currentTier);
  p.set('archetype', document.getElementById('sel-arch').value);
  p.set('hv', document.getElementById('sel-hv').value);
  p.set('entry', document.getElementById('sel-entry').value);
  p.set('theme', currentTheme);
  p.set('stage2_only', document.getElementById('chk-stage2').checked);
  p.set('peer_cluster_only', document.getElementById('chk-peer').checked);
  p.set('exclude_extended', document.getElementById('chk-no-ext').checked);
  p.set('exclude_loose', document.getElementById('chk-no-loose').checked);
  p.set('exclude_front_loaded', document.getElementById('chk-no-front').checked);
  const ms = document.getElementById('inp-min-score').value;
  if (ms !== '') p.set('min_score', ms);
  const mp = document.getElementById('f-min-price').value;
  if (mp !== '') p.set('min_price', mp);
  const mc = document.getElementById('f-min-chg').value;
  if (mc !== '') p.set('min_chg_pct', mc);
  const mr = document.getElementById('f-min-rvol').value;
  if (mr !== '') p.set('min_proj_rvol', mr);
  const mx = document.getElementById('f-max-ext50').value;
  if (mx !== '') p.set('max_ext50_atr', mx);
  const q = document.getElementById('inp-search').value.trim();
  if (q) p.set('search', q);
  p.set('sort_by', currentSort);
  p.set('asc', String(currentAsc));
  return p;
}

function setTier(t) {
  currentTier = t;
  document.querySelectorAll('#tier-group .seg-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.tier === t);
  });
  loadSnapshot();
}

function setThemeFilter(th) {
  currentTheme = (currentTheme === th) ? 'all' : th;
  loadSnapshot();
}

function setSort(col) {
  if (currentSort === col) {
    currentAsc = !currentAsc;
  } else {
    currentSort = col;
    currentAsc = (col === 'symbol' || col === 'tier');
  }
  loadSnapshot();
}

function renderClusters(clusters) {
  const bar = document.getElementById('clusters-bar');
  const label = '<span class="clusters-label">Hot Peer Clusters:</span>';
  if (!clusters || clusters.length === 0) {
    bar.innerHTML = label + '<span style="color:var(--text-dim); font-size:11px;">None &ge; 3 strong closes</span>';
    return;
  }
  const chips = clusters.slice(0, 12).map(c => {
    const active = currentTheme === c.group ? 'active' : '';
    const esc = c.group.replace(/'/g, "\\'");
    return `<button class="cluster-chip ${active}" onclick="setThemeFilter('${esc}')" title="${c.top_tickers}">
      <span>${c.group}</span>
      <span style="color:#60a5fa; font-family:'JetBrains Mono',monospace;">${c.strong_count}/${c.total_liquid} (${c.breadth_pct}%)</span>
    </button>`;
  }).join('');
  const clr = currentTheme !== 'all' ? `<button class="cluster-chip" onclick="setThemeFilter('all')">✕ Clear (${currentTheme})</button>` : '';
  bar.innerHTML = label + clr + chips;
}

function renderTable() {
  const tbody = document.getElementById('hits-tbody');
  if (!currentResults.length) {
    tbody.innerHTML = '<tr><td colspan="13" style="text-align:center; padding:24px; color:var(--text-dim); font-family:Inter,sans-serif;">No HVC tickers match the current filters.</td></tr>';
    return;
  }
  tbody.innerHTML = currentResults.map(r => {
    const sel = r.symbol === selectedSymbol ? 'selected' : '';
    const chgCls = r.chg_pct >= 0 ? 'pos' : 'neg';
    const gapCls = r.gap_pct >= 0 ? 'pos' : 'neg';
    const hvCls = r.hv_tag && r.hv_tag !== '--' ? `hv-pill hv-${r.hv_tag}` : '';
    let extCell = '--';
    if (r.ext50_atr !== null && r.ext50_atr !== undefined) {
      const ev = Number(r.ext50_atr);
      const sign = ev >= 0 ? '+' : '';
      let extAttr = '';
      if (ev >= 4.5) extAttr = 'class="neg"';
      else if (ev >= 3.0) extAttr = 'style="color:#fbbf24;"';
      else if (ev >= -1.0) extAttr = 'class="pos"';
      extCell = `<span ${extAttr}>${sign}${ev.toFixed(1)}</span>`;
    }
    const vw = r.last_vs_vwap_pct !== null && r.last_vs_vwap_pct !== undefined
      ? `<span class="${r.last_vs_vwap_pct >= 0 ? 'pos' : 'neg'}">${r.last_vs_vwap_pct >= 0 ? '+' : ''}${r.last_vs_vwap_pct.toFixed(1)}%</span>`
      : '--';
    const pg = (r.peer_group && r.peer_group !== '--' && r.peer_strong_count > 0)
      ? `${r.peer_group.slice(0, 8)}(${r.peer_strong_count})`
      : '--';
    return `<tr class="${sel}" data-sym="${r.symbol}" onclick="selectSymbol('${r.symbol}', false)">
      <td class="left"><span class="tier-badge tier-${r.tier}">${r.tier}</span></td>
      <td><b>${r.score.toFixed(1)}</b></td>
      <td class="left sym-cell">${r.symbol}</td>
      <td>${r.price.toFixed(2)}</td>
      <td class="${chgCls}">${r.chg_pct >= 0 ? '+' : ''}${r.chg_pct.toFixed(1)}%</td>
      <td class="${gapCls}">${r.gap_pct >= 0 ? '+' : ''}${r.gap_pct.toFixed(1)}%</td>
      <td>${r.dcr.toFixed(2)}</td>
      <td>${r.proj_rvol.toFixed(1)}x</td>
      <td class="left"><span class="${hvCls}">${r.hv_tag || '--'}</span></td>
      <td>${extCell}</td>
      <td>${r.rs_score !== null && r.rs_score !== undefined ? r.rs_score : '--'}</td>
      <td>${vw}</td>
      <td class="left" style="color:var(--text-muted);">${pg}</td>
    </tr>`;
  }).join('');
}

async function loadSnapshot() {
  const params = buildFilterParams();
  const res = await fetch('/api/snapshot?' + params.toString());
  const data = await res.json();

  const spy = data.spy || {};
  const spyEl = document.getElementById('pill-spy');
  if (spy.live_close || spy.prev_close) {
    const px = spy.live_close || spy.prev_close;
    const chg = spy.live_chg_pct !== undefined && spy.live_chg_pct !== null ? `${spy.live_chg_pct >= 0 ? '+' : ''}${spy.live_chg_pct}%` : '--';
    const ma = spy.bull_50 === true ? '>50SMA' : (spy.bull_50 === false ? '<50SMA' : '--');
    spyEl.textContent = `SPY ${px} (${chg}, ${ma})`;
    spyEl.className = 'meta-pill ' + (spy.bull_50 ? 'green' : 'red');
  }
  const sessEl = document.getElementById('pill-session');
  if (data.has_snapshot) {
    const boPct = data.elapsed_vol_frac_breakout ? Math.round(data.elapsed_vol_frac_breakout * 100) + '% vol' : '';
    sessEl.textContent = `${(data.mode || '').toUpperCase()} · ${data.now_et || data.session_date} (${boPct})`;
    const replayInp = document.getElementById('inp-replay-date');
    if (data.session_date && replayInp && !replayInp.value) {
      replayInp.value = data.session_date;
    }
  } else {
    sessEl.textContent = document.getElementById('btn-scan-live')
      ? 'No snapshot yet — click Scan Live'
      : 'No snapshot uploaded yet';
  }
  document.getElementById('pill-count').textContent = `${data.count || 0} / ${data.total_hits || 0} hits`;

  renderClusters(data.hot_clusters || []);
  currentResults = data.results || [];
  renderTable();

  if (currentResults.length > 0) {
    const stillHere = currentResults.find(r => r.symbol === selectedSymbol);
    selectSymbol(stillHere ? stillHere.symbol : currentResults[0].symbol, false);
  }
}

function initChart() {
  const box = document.getElementById('chart-box');
  chart = LightweightCharts.createChart(box, {
    layout: { background: { color: '#090d16' }, textColor: '#94a3b8' },
    grid: { vertLines: { color: '#131c2e' }, horzLines: { color: '#131c2e' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: '#1f293d', autoScale: true, scaleMargins: { top: 0.08, bottom: 0.24 } },
    timeScale: { borderColor: '#1f293d', rightOffset: 12, timeVisible: true, secondsVisible: false },
  });
  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981', downColor: '#ef4444',
    borderUpColor: '#10b981', borderDownColor: '#ef4444',
    wickUpColor: '#10b981', wickDownColor: '#ef4444',
  });
  volSeries = chart.addHistogramSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: '',
  });
  volSeries.priceScale().applyOptions({ autoScale: true, scaleMargins: { top: 0.78, bottom: 0.0 } });

  lineSeries.ema10 = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
  lineSeries.ema20 = chart.addLineSeries({ color: '#f59e0b', lineWidth: 1, priceLineVisible: false, lastValueVisible: false });
  lineSeries.sma50 = chart.addLineSeries({ color: '#a855f7', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
  lineSeries.sma200 = chart.addLineSeries({ color: '#ef4444', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false });
  lineSeries.vwap = chart.addLineSeries({ color: '#e879f9', lineWidth: 2, priceLineVisible: false, lastValueVisible: true });

  new ResizeObserver(() => {
    if (chart && box) chart.resize(box.clientWidth, box.clientHeight);
  }).observe(box);
}

function clearPriceLines() {
  priceLines.forEach(pl => {
    try { candleSeries.removePriceLine(pl); } catch (_) {}
  });
  priceLines = [];
}

function renderDossier(hit) {
  const el = document.getElementById('dossier');
  if (!hit) {
    el.innerHTML = '<div style="color:var(--text-dim);">No dossier data.</div>';
    return;
  }
  const vwTxt = hit.last_vs_vwap_pct !== null && hit.last_vs_vwap_pct !== undefined
    ? `${hit.last_vs_vwap_pct >= 0 ? '+' : ''}${hit.last_vs_vwap_pct.toFixed(2)}% (${hit.above_vwap_pct ?? '--'}% bars)`
    : '--';
  const pmTxt = hit.pm_new_high === true ? 'Yes (PM >= AM)' : (hit.pm_new_high === false ? 'No' : 'Pre-noon');
  const extLive = (hit.ext50_atr !== null && hit.ext50_atr !== undefined)
    ? `${hit.ext50_atr >= 0 ? '+' : ''}${hit.ext50_atr}`
    : '--';
  const extPre = (hit.prev_ext50_atr !== null && hit.prev_ext50_atr !== undefined)
    ? ` (pre ${hit.prev_ext50_atr >= 0 ? '+' : ''}${hit.prev_ext50_atr})`
    : '';
  el.innerHTML = `
    <div class="plan-strip">
      <div class="plan-pill">Tier: <b>${hit.tier} (${hit.score})</b></div>
      <div class="plan-pill">Archetype: <b>${hit.archetype}</b></div>
      <div class="plan-pill">Entry: <b>${hit.entry_style}</b></div>
      <div class="plan-pill">HVC Close: <b>${hit.price.toFixed(2)}</b></div>
      <div class="plan-pill">Stop (ATR-floor): <b style="color:#f87171;">${hit.stop_px.toFixed(2)} (${hit.risk_pct.toFixed(1)}%)</b></div>
      <div class="plan-pill">Flags: <b>${hit.flags}</b></div>
    </div>
    <div class="dossier-grid">
      <div class="metric-box"><div class="metric-lbl">1D Chg / Gap / Body</div><div class="metric-val">${hit.chg_pct >= 0 ? '+' : ''}${hit.chg_pct}% / ${hit.gap_pct >= 0 ? '+' : ''}${hit.gap_pct}% / ${hit.body_pct}%</div></div>
      <div class="metric-box"><div class="metric-lbl">Closing Range (DCR)</div><div class="metric-val">${hit.dcr.toFixed(2)}</div></div>
      <div class="metric-box" title="Med 50d RVOL: ${hit.med_rvol ?? hit.proj_rvol}x | Curve: ${hit.vol_curve_src || 'universe_50d'}"><div class="metric-lbl">Proj RVOL / Time Frac</div><div class="metric-val">${hit.proj_rvol}x @ ${Math.round((hit.vol_frac || 1) * 100)}% (${hit.hv_tag})</div></div>
      <div class="metric-box"><div class="metric-lbl">Range / Ext50 (ATR)</div><div class="metric-val">${hit.bar_rng_atr}x / ${extLive}${extPre}</div></div>
      <div class="metric-box"><div class="metric-lbl">Prior 10d Rng / VolDry</div><div class="metric-val">${hit.prior_10d_rng_pct}% / ${hit.prior_5d_vol_ratio}x</div></div>
      <div class="metric-box"><div class="metric-lbl">RS / Med $Vol 20d</div><div class="metric-val">${hit.rs_score ?? '--'} / $${hit.med_dvol20_m}M</div></div>
      <div class="metric-box"><div class="metric-lbl">VWAP & Control</div><div class="metric-val">${vwTxt}</div></div>
      <div class="metric-box"><div class="metric-lbl">PM HOD / Late Pace</div><div class="metric-val">${pmTxt} · ${hit.late_vol_ratio ?? '--'}x</div></div>
    </div>
    <div class="peer-bar">
      <b>Sector / Theme:</b> ${hit.sector} · ${hit.theme} &nbsp;|&nbsp;
      <b>Peer Cluster:</b> ${hit.peer_group} (${hit.peer_strong_count} strong, ${hit.peer_hvc_count} HVC/PP, ${hit.peer_breadth_pct}% breadth) — <i>${hit.peer_examples}</i>
    </div>
  `;
}

async function selectSymbol(sym, scrollIntoView = true) {
  selectedSymbol = sym;
  renderTable();
  if (scrollIntoView) {
    const row = document.querySelector(`tr[data-sym="${sym}"]`);
    if (row) row.scrollIntoView({ block: 'nearest' });
  }

  const hitLocal = currentResults.find(r => r.symbol === sym);
  document.getElementById('ch-sym').textContent = hitLocal ? `${hitLocal.exchange}:${sym}` : sym;
  document.getElementById('ch-px').textContent = hitLocal ? `$${hitLocal.price.toFixed(2)}` : '--';
  const chgEl = document.getElementById('ch-chg');
  if (hitLocal) {
    chgEl.textContent = `${hitLocal.chg_pct >= 0 ? '+' : ''}${hitLocal.chg_pct.toFixed(2)}%`;
    chgEl.className = hitLocal.chg_pct >= 0 ? 'pos' : 'neg';
    document.getElementById('btn-open-tv').href = `https://www.tradingview.com/chart/?symbol=${encodeURIComponent(hitLocal.exchange + ':' + sym)}`;
  }

  // Preserve X-axis pan/zoom when staying on the same timeframe
  let savedRange = null;
  if (chart && lastChartTf === currentTf) {
    try { savedRange = chart.timeScale().getVisibleLogicalRange(); } catch (_) {}
  }

  const res = await fetch(`/api/chart/${encodeURIComponent(sym)}?tf=${currentTf}`);
  const data = await res.json();
  if (selectedSymbol !== sym) return;
  const noteEl = document.getElementById('chart-note');
  if (data.error || !data.candles || !data.candles.length) {
    candleSeries.setData([]);
    volSeries.setData([]);
    Object.values(lineSeries).forEach(s => s.setData([]));
    clearPriceLines();
    noteEl.textContent = data.error || data.note || 'No bars available.';
    noteEl.style.display = 'block';
    renderDossier(data.hit || hitLocal);
    return;
  }
  noteEl.style.display = 'none';

  candleSeries.setData(data.candles);
  volSeries.setData(data.volumes || []);
  lineSeries.ema10.setData(overlays.ema10 && currentTf === '1d' ? (data.ema10 || []) : []);
  lineSeries.ema20.setData(overlays.ema20 && currentTf === '1d' ? (data.ema20 || []) : []);
  lineSeries.sma50.setData(overlays.sma50 && currentTf === '1d' ? (data.sma50 || []) : []);
  lineSeries.sma200.setData(overlays.sma200 && currentTf === '1d' ? (data.sma200 || []) : []);
  lineSeries.vwap.setData(currentTf === '5m' ? (data.vwap || []) : []);

  clearPriceLines();
  const lv = data.levels || {};
  if (overlays.levels) {
    if (lv.hvc_level) priceLines.push(candleSeries.createPriceLine({ price: lv.hvc_level, color: '#3b82f6', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'HVC' }));
    if (lv.stop_px) priceLines.push(candleSeries.createPriceLine({ price: lv.stop_px, color: '#ef4444', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: 'STOP' }));
    if (lv.prev_close) priceLines.push(candleSeries.createPriceLine({ price: lv.prev_close, color: '#64748b', lineWidth: 1, lineStyle: 3, axisLabelVisible: false, title: 'PrevC' }));
  }

  if (savedRange && lastChartTf === currentTf && savedRange.from < data.candles.length - 3) {
    try { chart.timeScale().setVisibleLogicalRange(savedRange); } catch (_) { chart.timeScale().fitContent(); }
  } else {
    chart.timeScale().fitContent();
  }
  lastChartTf = currentTf;

  // Toggle right priceScale autoScale false -> true synchronously and on next frame so Y-axis always fits newly loaded prices
  chart.priceScale('right').applyOptions({ autoScale: false });
  chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.24 } });
  volSeries.priceScale().applyOptions({ autoScale: true, scaleMargins: { top: 0.78, bottom: 0.0 } });
  requestAnimationFrame(() => {
    if (!chart || selectedSymbol !== sym) return;
    chart.priceScale('right').applyOptions({ autoScale: false });
    chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.24 } });
    volSeries.priceScale().applyOptions({ autoScale: true, scaleMargins: { top: 0.78, bottom: 0.0 } });
  });
  const activeHit = data.hit || hitLocal;
  if (currentTf === '5m' && data.intraday_metrics && hitLocal) {
    Object.assign(hitLocal, {
      vwap: activeHit.vwap,
      last_vs_vwap_pct: activeHit.last_vs_vwap_pct,
      above_vwap_pct: activeHit.above_vwap_pct,
      pm_new_high: activeHit.pm_new_high,
      late_vol_ratio: activeHit.late_vol_ratio,
    });
    renderTable();
  }
  renderDossier(activeHit);
}

function setTimeframe(tf) {
  currentTf = tf;
  document.getElementById('tf-1d').classList.toggle('active', tf === '1d');
  document.getElementById('tf-5m').classList.toggle('active', tf === '5m');
  if (selectedSymbol) selectSymbol(selectedSymbol, false);
}

function toggleOverlay(key) {
  overlays[key] = !overlays[key];
  document.getElementById('ov-' + key).classList.toggle('active', overlays[key]);
  if (selectedSymbol) selectSymbol(selectedSymbol, false);
}

async function startScan(mode) {
  const body = {
    mode,
    include_developing: true,
    min_price: parseFloat(document.getElementById('sp-price').value || '2'),
    min_dvol: parseFloat(document.getElementById('sp-dvol').value || '15'),
    min_rvol: parseFloat(document.getElementById('sp-rvol').value || '1.5'),
    min_chg: parseFloat(document.getElementById('sp-chg').value || '0'),
    min_dcr: parseFloat(document.getElementById('sp-dcr').value || '0.70'),
    allow_gap_down_reversal: document.getElementById('sp-gap-rev').checked,
    fetch_5m: document.getElementById('sp-fetch-5m').checked,
  };
  if (mode === 'offline') {
    const d = document.getElementById('inp-replay-date').value;
    if (!d) { alert('Pick a historical date first.'); return; }
    body.offline_date = d;
  }
  const res = await fetch('/api/scan/start', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
  if (res.status === 409) {
    pollScanStatus();
    return;
  }
  if (!res.ok) {
    const err = await res.json();
    alert('Scan error: ' + (err.error || res.status));
    return;
  }
  document.getElementById('scan-banner').classList.add('active');
  document.getElementById('btn-scan-live').disabled = true;
  document.getElementById('btn-replay').disabled = true;
  pollScanStatus();
}

async function pollScanStatus() {
  if (pollTimer) clearTimeout(pollTimer);
  const res = await fetch('/api/scan/status');
  const st = await res.json();
  const banner = document.getElementById('scan-banner');
  if (!banner) return;
  document.getElementById('scan-msg').textContent = st.message || 'Working...';
  document.getElementById('scan-fill').style.width = `${st.pct || 0}%`;
  document.getElementById('scan-elapsed').textContent = `${(st.elapsed_sec || 0).toFixed(1)}s`;

  if (st.running) {
    if (banner) banner.classList.add('active');
    pollTimer = setTimeout(pollScanStatus, 1000);
  } else {
    const bLive = document.getElementById('btn-scan-live');
    const bReplay = document.getElementById('btn-replay');
    if (bLive) bLive.disabled = false;
    if (bReplay) bReplay.disabled = false;
    if (st.phase === 'done') {
      if (banner) setTimeout(() => banner.classList.remove('active'), 2500);
      loadSnapshot();
    } else if (st.phase === 'error' && banner) {
      banner.classList.add('active');
    }
  }
}

function copyTradingViewQuick() {
  if (!currentResults.length) { alert('No tickers to copy.'); return; }
  const txt = currentResults.map(r => r.full_symbol).join(', ');
  navigator.clipboard.writeText(txt).then(() => {
    alert(`Copied ${currentResults.length} TradingView symbols to clipboard!`);
  });
}

function buildTVExportURL() {
  const p = buildFilterParams();
  p.set('format', document.getElementById('tv-fmt').value);
  p.set('include_exchange', document.getElementById('tv-exch').checked ? '1' : '0');
  const lim = document.getElementById('tv-limit').value;
  if (lim) p.set('limit', lim);
  return '/api/export/tradingview?' + p.toString();
}

async function refreshTVPreview() {
  const res = await fetch(buildTVExportURL());
  document.getElementById('tv-preview').value = await res.text();
}

function openTVModal() {
  document.getElementById('tv-modal').classList.add('open');
  refreshTVPreview();
}

function closeTVModal() {
  document.getElementById('tv-modal').classList.remove('open');
}

function copyTVModalText() {
  const txt = document.getElementById('tv-preview').value;
  navigator.clipboard.writeText(txt).then(() => alert('TradingView watchlist copied to clipboard!'));
}

function downloadTVFile() {
  window.location.href = buildTVExportURL();
}

document.addEventListener('keydown', (e) => {
  if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
  if (!currentResults.length) return;
  const idx = currentResults.findIndex(r => r.symbol === selectedSymbol);
  let nextIdx = null;
  if (e.key === 'ArrowDown' || e.key === 'j') {
    nextIdx = idx < 0 ? 0 : Math.min(idx + 1, currentResults.length - 1);
  } else if (e.key === 'ArrowUp' || e.key === 'k') {
    nextIdx = idx < 0 ? 0 : Math.max(idx - 1, 0);
  } else if (e.key === 'Home') {
    nextIdx = 0;
  } else if (e.key === 'End') {
    nextIdx = currentResults.length - 1;
  }
  if (nextIdx !== null && nextIdx !== idx) {
    e.preventDefault();
    selectSymbol(currentResults[nextIdx].symbol, true);
  }
});

window.addEventListener('DOMContentLoaded', () => {
  initChart();
  loadSnapshot();
});
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="EOD HVC Long Studio Web Server (Port 8797)")
    parser.add_argument("--port", type=int, default=PORT, help="Port to listen on (default 8797)")
    parser.add_argument("--scan-on-start", action="store_true", help="Trigger a live yfinance scan in background on startup")
    args = parser.parse_args()

    # Warm label caches once on main thread when running with full local codebase
    if hs is not None:
        hs.labels.load()
    get_report()
    if args.scan_on_start and not _is_read_only():
        with _SCAN_LOCK:
            _SCAN_STATE.update({
                "running": True,
                "mode": "live",
                "phase": "starting",
                "pct": 2.0,
                "message": "Starting background live scan...",
                "started_at": time.time(),
                "elapsed_sec": 0.0,
                "error": None,
            })
        threading.Thread(
            target=_run_scan_worker,
            args=({"mode": "live", "include_developing": True},),
            daemon=True,
        ).start()

    print(f"[*] Starting EOD HVC Long Studio on http://127.0.0.1:{args.port} ...")
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
