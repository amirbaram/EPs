#!/usr/bin/env python3
"""serve_lbr.py — LBR & Shannon Quantitative Screener & Playbook Studio (Port 8791).

3-Pane web workspace integrating Linda Bradford Raschke's quantitative swing/volatility
models (`LBR Next-Day Predictor v8.2` & `LBR Native Pine Screener v7.2`) with Brian
Shannon's Moving Average Stage Analysis, Multi-Timeframe Matrix, and Session VWAP rules:
  1. Left/Bottom Screener Pane: 1-Click Playbook Presets & 10-Column Native Screener Table.
  2. Center Chart Pane: Interactive Candlestick Chart with Purple Impulse Bar highlighting,
     5-SMA / 20-EMA / 50-SMA / Keltner Channels, Session VWAP, POC Magnet, 3BT Lines,
     Entry/Stop/T1/T2 price lines, and synchronized 3/10 Oscillator (`oscFast`/`oscSlow`) sub-pane.
  3. Right Playbook Pane: Exact 9-Row LBR v8.2 Playbook Dashboard (including click-to-inspect
     historical bars), 4-Timeframe Shannon MTF Conflict Matrix, and Playbook Reference Drawer.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from flask import Flask, Response, render_template_string, request

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import datastore  # noqa: E402
from lbr import lbr_shannon_engine as lbr_eng  # noqa: E402

PORT = int(os.environ.get("PORT", 8791))

app = Flask(__name__)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.generic):
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    return obj


def jsonify(*args: Any, **kwargs: Any) -> Response:
    payload = args[0] if (args and not kwargs) else (kwargs if not args else list(args))
    return Response(json.dumps(_sanitize_json(payload), allow_nan=False), mimetype="application/json")


@app.after_request
def add_cors_headers(response: Response) -> Response:
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, PUT, DELETE"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


# Thread-safe in-memory caches (cleared by /api/reload_dataset)
_CACHE_LOCK = threading.Lock()
_SCAN_CACHE: Dict[Tuple[str, str, bool, str, str], Tuple[float, List[Dict[str, Any]]]] = {}
_EVAL_CACHE: Dict[Tuple[str, str, str, bool], Tuple[float, pd.DataFrame, Dict[str, Any], Optional[pd.DataFrame]]] = {}
_PARITY_CACHE: Optional[Tuple[float, Dict[str, Any]]] = None
_CACHE_TTL_SEC = 300.0


def _get_available_dates(universe: str = "futures", limit: int = 260) -> List[str]:
    u_l = (universe or "futures").strip().lower()
    ref_sym = "NQ=F" if u_l == "futures" else "SPY"
    df_ref = datastore.load_bars(ref_sym)
    if df_ref is None or df_ref.empty:
        df_ref = datastore.load_bars("SPY")
    if df_ref is None or df_ref.empty:
        return []
    td = lbr_eng._extract_trade_dates_for_slicing(df_ref, is_intraday=False, is_futures=(ref_sym == "NQ=F"))
    uniq = sorted({str(x)[:10] for x in td if len(str(x)) >= 10})
    return uniq[-limit:]


def _get_evaluated_bundle(
    symbol: str,
    tf: str,
    as_of_date: str = "",
    use_prior_bar: bool = False,
) -> Optional[Tuple[pd.DataFrame, Dict[str, Any], Optional[pd.DataFrame]]]:
    tf_norm = lbr_eng._normalize_tf_label(tf)
    a_clean = str(as_of_date or "").strip()[:10]
    base_key = (symbol.upper(), tf_norm, "__FULL__", False)
    now = time.time()
    cached_full = None
    with _CACHE_LOCK:
        cached = _EVAL_CACHE.get(base_key)
        if cached is not None and (now - cached[0]) < _CACHE_TTL_SEC:
            cached_full = (cached[1], cached[3])

    if cached_full is None:
        pair_full = lbr_eng.evaluate_symbol_lbr(
            symbol,
            tf=tf_norm,
            use_prior_bar=False,
            as_of_date=None,
            include_next_day_30m=False,
        )
        if pair_full is None:
            return None
        df_full, _ = pair_full
        m30_df = None
        if tf_norm == "1D":
            try:
                m30_df = lbr_eng.load_symbol_timeframe_bars(symbol, "30m")
            except Exception:
                m30_df = None
        with _CACHE_LOCK:
            if len(_EVAL_CACHE) > 250:
                _EVAL_CACHE.clear()
            _EVAL_CACHE[base_key] = (now, df_full, {}, m30_df)
    else:
        df_full, m30_df = cached_full

    if df_full is None or df_full.empty:
        return None

    n_bars = len(df_full)
    if a_clean:
        td_arr = df_full["tradeDate"].astype(str).str[:10].to_numpy()
        valid_pos = np.where(td_arr <= a_clean)[0]
        if len(valid_pos) == 0:
            return None
        pos = int(valid_pos[-1])
        if use_prior_bar and pos >= 1:
            pos -= 1
    else:
        pos = max(0, n_bars - 2) if use_prior_bar else (n_bars - 1)

    dash = lbr_eng.build_playbook_dashboard(
        df_full,
        idx=pos,
        symbol=symbol,
        tf=tf_norm,
        use_prior_bar=use_prior_bar,
        next_day_30m_bars=m30_df,
    )
    return df_full, dash, m30_df


def _get_evaluated_df(symbol: str, tf: str, as_of_date: str = "") -> Optional[pd.DataFrame]:
    bundle = _get_evaluated_bundle(symbol, tf, as_of_date=as_of_date, use_prior_bar=False)
    return None if bundle is None else bundle[0]


def _run_full_universe_scan(
    universe: str,
    tf: str,
    use_prior_bar: bool,
    custom_symbols_csv: str,
    as_of_date: str = "",
) -> Tuple[List[Dict[str, Any]], float]:
    tf_norm = lbr_eng._normalize_tf_label(tf)
    u_key = (universe or "futures").strip().lower()
    c_key = ",".join(s.strip().upper() for s in custom_symbols_csv.split(",") if s.strip())
    a_clean = str(as_of_date or "").strip()[:10]
    cache_key = (u_key, tf_norm, bool(use_prior_bar), c_key, a_clean)
    now = time.time()

    with _CACHE_LOCK:
        cached = _SCAN_CACHE.get(cache_key)
        if cached is not None and (now - cached[0]) < _CACHE_TTL_SEC:
            return cached[1], 0.0

    t0 = time.time()
    custom_list = [s for s in c_key.split(",") if s] if c_key else None
    syms = lbr_eng.get_universe_symbols(u_key, custom_symbols=custom_list)
    rows = lbr_eng.scan_universe_lbr(
        syms,
        tf=tf_norm,
        use_prior_bar=use_prior_bar,
        preset="all",
        as_of_date=(a_clean or None),
    )
    elapsed_ms = round((time.time() - t0) * 1000.0, 1)

    with _CACHE_LOCK:
        if len(_SCAN_CACHE) > 64:
            _SCAN_CACHE.clear()
        _SCAN_CACHE[cache_key] = (now, rows)
    return rows, elapsed_ms


def _filter_rows_by_preset(rows: List[Dict[str, Any]], preset: str) -> List[Dict[str, Any]]:
    p = (preset or "all").strip().lower()
    if p == "all":
        return rows
    out: List[Dict[str, Any]] = []
    for r in rows:
        pb = int(r["pbID"])
        conv = int(r["convTier"])
        stg = int(r["stageCode"])
        coil = int(r["contractScore"])
        pre_cl = int(r["preCloseAction"])
        td_score = int(r.get("trendDayScore", 0))
        if p == "trend_day_likely" and (td_score >= 60 and pb != -10):
            out.append(r)
        elif p == "high_conv" and (conv == 3 and pb != 0):
            out.append(r)
        elif p == "coiled_breakout" and (pb in (3, -3) or (coil >= 1 and pb in (5, -5, 6, -6))):
            out.append(r)
        elif p == "pullback_buy" and (pb in (2, 4, 5, 6) and conv >= 2):
            out.append(r)
        elif p == "div_310" and (pb in (8, -8)):
            out.append(r)
        elif p == "sma5_cross" and (pb in (4, -4, 5, -5)):
            out.append(r)
        elif p == "trap_impulse" and (pb in (6, -6, 7, -7)):
            out.append(r)
        elif p == "z_day_climax" and (pb in (-10, 9, -9)):
            out.append(r)
        elif p == "stage4_short" and (stg <= -1 and pb in (-2, -3, -4, -5, -6, -7, -8, -9)):
            out.append(r)
        elif p == "pre_close_345" and (pre_cl != 0 and conv == 3):
            out.append(r)
        elif p == "opening_vwap_10am":
            op = str(r.get("openingType", ""))
            if op in ("OPEN_DRIVE", "OPEN_TEST_REJECT") or (abs(pb) >= 2 and conv >= 2):
                out.append(r)
    return out


def _compute_scan_summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {
        "total": len(rows),
        "trend_day_likely": 0,
        "high_conv": 0,
        "coiled_breakout": 0,
        "pullback_buy": 0,
        "div_310": 0,
        "sma5_cross": 0,
        "trap_impulse": 0,
        "z_day_climax": 0,
        "stage4_short": 0,
        "pre_close_345": 0,
        "opening_vwap_10am": 0,
        "stage2_count": 0,
        "stage4_count": 0,
    }
    for r in rows:
        pb = int(r["pbID"])
        conv = int(r["convTier"])
        stg = int(r["stageCode"])
        coil = int(r["contractScore"])
        pre_cl = int(r["preCloseAction"])
        td_score = int(r.get("trendDayScore", 0))
        if td_score >= 60 and pb != -10:
            counts["trend_day_likely"] += 1
        if stg == 2:
            counts["stage2_count"] += 1
        elif stg == -4:
            counts["stage4_count"] += 1
        if conv == 3 and pb != 0:
            counts["high_conv"] += 1
        if pb in (3, -3) or (coil >= 1 and pb in (5, -5, 6, -6)):
            counts["coiled_breakout"] += 1
        if pb in (2, 4, 5, 6) and conv >= 2:
            counts["pullback_buy"] += 1
        if pb in (8, -8):
            counts["div_310"] += 1
        if pb in (4, -4, 5, -5):
            counts["sma5_cross"] += 1
        if pb in (6, -6, 7, -7):
            counts["trap_impulse"] += 1
        if pb in (-10, 9, -9):
            counts["z_day_climax"] += 1
        if stg <= -1 and pb in (-2, -3, -4, -5, -6, -7, -8, -9):
            counts["stage4_short"] += 1
        if pre_cl != 0 and conv == 3:
            counts["pre_close_345"] += 1
        if str(r.get("openingType", "")) in ("OPEN_DRIVE", "OPEN_TEST_REJECT") or (abs(pb) >= 2 and conv >= 2):
            counts["opening_vwap_10am"] += 1
    return counts


def _serialize_chart_bars(
    df_out: pd.DataFrame,
    tf_norm: str,
    limit: int = 400,
    center_idx: Optional[int] = None,
) -> List[Dict[str, Any]]:
    if df_out is None or df_out.empty:
        return []
    n_total = len(df_out)
    eff_limit = max(60, min(limit, 1500))
    if center_idx is not None and 0 <= center_idx < n_total:
        post_bars = max(120, eff_limit // 3)
        end_idx = min(n_total, center_idx + post_bars + 1)
        start_idx = max(0, end_idx - eff_limit)
    else:
        end_idx = n_total
        start_idx = max(0, n_total - eff_limit)
    sub = df_out.iloc[start_idx:end_idx]
    is_intra = tf_norm != "1D"

    bars: List[Dict[str, Any]] = []
    seen_times: set = set()
    for orig_pos, (_, r) in enumerate(sub.iterrows(), start=start_idx):
        if is_intra:
            ts_val = int(pd.Timestamp(str(r["iso_time"])).tz_localize("UTC").timestamp())
            while ts_val in seen_times:
                ts_val += 60
            seen_times.add(ts_val)
            t_out: Any = ts_val
        else:
            d_str = str(r["tradeDate"])
            if d_str in seen_times:
                continue
            seen_times.add(d_str)
            t_out = d_str

        bars.append(
            {
                "origIdx": int(orig_pos),
                "time": t_out,
                "dateStr": str(r["dateStr"]),
                "iso_time": str(r["iso_time"]),
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": float(r["volume"]) if "volume" in r.index and pd.notna(r["volume"]) else 0.0,
                "sma5": None if pd.isna(r["sma5"]) else round(float(r["sma5"]), 4),
                "ema20": None if pd.isna(r["ema20"]) else round(float(r["ema20"]), 4),
                "sma50": None if pd.isna(r["sma50"]) else round(float(r["sma50"]), 4),
                "kcUpper": None if pd.isna(r["kcUpper"]) else round(float(r["kcUpper"]), 4),
                "kcLower": None if pd.isna(r["kcLower"]) else round(float(r["kcLower"]), 4),
                "sessVWAP": None if pd.isna(r["sessVWAP"]) else round(float(r["sessVWAP"]), 4),
                "dPrevMid": None if pd.isna(r["dPrevMid"]) else round(float(r["dPrevMid"]), 4),
                "oscFast": None if pd.isna(r["oscFast"]) else round(float(r["oscFast"]), 4),
                "oscSlow": None if pd.isna(r["oscSlow"]) else round(float(r["oscSlow"]), 4),
                "pinballRSI": None if pd.isna(r["pinballRSI"]) else round(float(r["pinballRSI"]), 1),
                "tpMetric": None if pd.isna(r["tpMetric"]) else round(float(r["tpMetric"]), 1),
                "pbID": int(r["pbID"]),
                "convTier": int(r["convTier"]),
                "stageCode": int(r["stageCode"]),
                "contractScore": int(r["contractScore"]),
                "dist50ATR": round(float(r["dist50ATR"]), 2),
                "preCloseAction": int(r["preCloseAction"]),
                "reasonTag": str(r["reasonTag"]),
                "entryPrice": None if pd.isna(r["entryPrice"]) else round(float(r["entryPrice"]), 4),
                "stopPrice": None if pd.isna(r["stopPrice"]) else round(float(r["stopPrice"]), 4),
                "target1": None if pd.isna(r["target1"]) else round(float(r["target1"]), 4),
                "target2": None if pd.isna(r["target2"]) else round(float(r["target2"]), 4),
                "is3BT": bool(r["is3BT"]),
                "prev2High": None if pd.isna(r["prev2High"]) else round(float(r["prev2High"]), 4),
                "prev2Low": None if pd.isna(r["prev2Low"]) else round(float(r["prev2Low"]), 4),
                "impulseBullKC": bool(r["impulseBullKC"]),
                "impulseBearKC": bool(r["impulseBearKC"]),
                "vwapReclaimLong": bool(r["vwapReclaimLong"]),
                "protectedInside": bool(r["protectedInside"]),
                "vwapRejectShort": bool(r["vwapRejectShort"]),
                "zDayReclaimLong": bool(r["zDayReclaimLong"]),
                "is1PMInflect": bool(r["is1PMInflect"]),
            }
        )
    return bars


# ==============================================================================
# API ENDPOINTS
# ==============================================================================
@app.route("/api/reload_dataset", methods=["GET", "POST", "OPTIONS"])
def api_reload_dataset():
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    global _PARITY_CACHE
    with _CACHE_LOCK:
        _SCAN_CACHE.clear()
        _EVAL_CACHE.clear()
        _PARITY_CACHE = None
    return jsonify({
        "status": "reloaded",
        "service": "LBR & Shannon Quantitative Screener & Playbook Studio",
        "port": PORT,
    })


@app.route("/api/available_dates")
def api_available_dates():
    universe = request.args.get("universe", "futures")
    limit = int(request.args.get("limit", 260))
    dates = _get_available_dates(universe, limit=limit)
    return jsonify({
        "status": "ok",
        "universe": universe,
        "latest_date": dates[-1] if dates else None,
        "dates": dates,
    })


@app.route("/api/scan")
def api_scan():
    universe = request.args.get("universe", "futures")
    tf = lbr_eng._normalize_tf_label(request.args.get("tf", "1D"))
    dash_source = request.args.get("dash_source", "bar0").strip().lower()
    use_prior_bar = dash_source == "bar1"
    preset = request.args.get("preset", "all").strip().lower()
    symbols_csv = request.args.get("symbols", "")
    search_q = request.args.get("q", "").strip().upper()
    as_of_date = request.args.get("as_of_date", "").strip()[:10]

    all_rows, elapsed_ms = _run_full_universe_scan(universe, tf, use_prior_bar, symbols_csv, as_of_date=as_of_date)
    summary = _compute_scan_summary(all_rows)
    filtered = _filter_rows_by_preset(all_rows, preset)
    if preset == "trend_day_likely":
        filtered = sorted(
            filtered,
            key=lambda r: (r.get("trendDayScore", 0), r.get("scanRank", 0), -r.get("tpMetric", 50.0)),
            reverse=True,
        )
    if search_q:
        filtered = [
            r for r in filtered
            if search_q in r["symbol"].upper() or search_q in r.get("pbName", "").upper() or search_q in r.get("reasonTag", "").upper()
        ]

    # Strip full 9-row dashboard & detailed 30m checklist object from bulk table payload
    compact_rows = []
    for r in filtered:
        cr = {k: v for k, v in r.items() if k not in ("rows", "open30mPlan")}
        compact_rows.append(cr)

    avail_dates = _get_available_dates(universe, limit=260)
    active_date = None
    if all_rows:
        active_date = str(all_rows[0].get("tradeDate") or all_rows[0].get("dateStr") or "")[:10]
    elif avail_dates:
        active_date = as_of_date or avail_dates[-1]

    return jsonify({
        "status": "ok",
        "universe": universe,
        "tf": tf,
        "dash_source": dash_source,
        "preset": preset,
        "as_of_date": as_of_date or None,
        "active_date": active_date,
        "available_dates": avail_dates,
        "elapsed_ms": elapsed_ms,
        "summary": summary,
        "count": len(compact_rows),
        "rows": compact_rows,
    })


@app.route("/api/symbol")
def api_symbol():
    symbol = request.args.get("symbol", "NQ=F").strip().upper()
    tf = lbr_eng._normalize_tf_label(request.args.get("tf", "1D"))
    dash_source = request.args.get("dash_source", "bar0").strip().lower()
    use_prior_bar = dash_source == "bar1"
    limit = int(request.args.get("limit", 400))
    inspect_idx_raw = request.args.get("inspect_idx")
    as_of_date = request.args.get("as_of_date", "").strip()[:10]

    bundle = _get_evaluated_bundle(symbol, tf, as_of_date=as_of_date, use_prior_bar=use_prior_bar)
    if bundle is None:
        return jsonify({"status": "error", "error": f"No data found for {symbol} on {tf}"}), 404
    df_out, default_dash, m30_df = bundle
    if df_out is None or df_out.empty:
        return jsonify({"status": "error", "error": f"No data found for {symbol} on {tf}"}), 404

    if inspect_idx_raw is not None and str(inspect_idx_raw).lstrip("-").isdigit():
        idx = int(inspect_idx_raw)
        dash = lbr_eng.build_playbook_dashboard(
            df_out,
            idx=idx,
            symbol=symbol,
            tf=tf,
            use_prior_bar=False,
            next_day_30m_bars=m30_df,
        )
    else:
        dash = default_dash
    eval_idx = int(dash.get("bar_index", len(df_out) - 1))
    bars = _serialize_chart_bars(
        df_out,
        tf,
        limit=limit,
        center_idx=eval_idx if (as_of_date or inspect_idx_raw is not None) else None,
    )
    as_of_bar_time = None
    as_of_bar_logical_idx = None
    for bi, b in enumerate(bars):
        if int(b.get("origIdx", -1)) == eval_idx:
            as_of_bar_time = b["time"]
            as_of_bar_logical_idx = bi
            break

    return jsonify({
        "status": "ok",
        "symbol": symbol,
        "tf": tf,
        "dash_source": dash_source,
        "as_of_date": as_of_date or None,
        "inspect_idx": eval_idx,
        "as_of_bar_time": as_of_bar_time,
        "as_of_bar_logical_idx": as_of_bar_logical_idx,
        "dashboard": dash,
        "bars": bars,
        "playbook_meta": lbr_eng.PLAYBOOK_META.get(int(dash.get("pbID", 0)), lbr_eng.PLAYBOOK_META[0]),
    })


@app.route("/api/mtf_matrix")
def api_mtf_matrix():
    symbol = request.args.get("symbol", "NQ=F").strip().upper()
    dash_source = request.args.get("dash_source", "bar0").strip().lower()
    use_prior_bar = dash_source == "bar1"
    as_of_date = request.args.get("as_of_date", "").strip()[:10]
    mtf = lbr_eng.scan_symbol_multitimeframe(symbol, use_prior_bar=use_prior_bar, as_of_date=(as_of_date or None))
    # Remove bulky rows array in compact MTF table
    compact_tf = {}
    for k, v in mtf["timeframes"].items():
        compact_tf[k] = {fld: val for fld, val in v.items() if fld not in ("rows", "open30mPlan")}
    return jsonify({
        "status": "ok",
        "symbol": symbol,
        "as_of_date": as_of_date or None,
        "timeframes": compact_tf,
        "shannon_guidance": mtf["shannon_guidance"],
    })


@app.route("/api/parity_audit")
def api_parity_audit():
    global _PARITY_CACHE
    now = time.time()
    with _CACHE_LOCK:
        if _PARITY_CACHE is not None and (now - _PARITY_CACHE[0]) < 3600.0:
            return jsonify(_PARITY_CACHE[1])

    t0 = time.time()
    tv_reports: Dict[str, Any] = {}
    tv_dir = ROOT / "lbr" / "TRADINGVIEW_CHART_DATA"
    csv_1d = tv_dir / "CME_MINI_NQ1!, 1D_d56d4.csv"
    log_1d_p = tv_dir / "pine-logs-LBR Predictor v8.2_f6bce.csv"
    csv_15m = tv_dir / "CME_MINI_NQ1!, 15_cc8f4.csv"
    log_15m_p = tv_dir / "pine-logs-LBR Predictor v8.2_6d753.csv"

    df_1d = None
    if csv_1d.exists() and log_1d_p.exists():
        df_1d = pd.read_csv(csv_1d)
        log_1d = pd.DataFrame([json.loads(m) for m in pd.read_csv(log_1d_p)["Message"]])
        res_1d = lbr_eng.run_lbr_engine(df_1d)
        tv_reports["NQ1!_1D"] = lbr_eng.verify_invariants_and_parity(res_1d, pine_log_df=log_1d, mintick=0.25)

    if csv_15m.exists() and log_15m_p.exists():
        df_15m = pd.read_csv(csv_15m)
        log_15m = pd.DataFrame([json.loads(m) for m in pd.read_csv(log_15m_p)["Message"]])
        res_15m = lbr_eng.run_lbr_engine(df_15m, daily_df=df_1d, is_intraday=True, is_futures=True)
        tv_reports["NQ1!_15m"] = lbr_eng.verify_invariants_and_parity(res_15m, pine_log_df=log_15m, mintick=0.25)

    datastore_reports: Dict[str, Any] = {}
    for sym in ("SPY", "QQQ", "NVDA", "NQ=F", "GC=F", "ES=F"):
        df_s = _get_evaluated_df(sym, "1D")
        if df_s is not None:
            datastore_reports[f"{sym}_1D"] = lbr_eng.verify_invariants_and_parity(df_s)

    all_ok = all(r.get("all_invariants_passed", False) for r in tv_reports.values()) and all(
        r.get("all_invariants_passed", False) for r in datastore_reports.values()
    )

    payload = {
        "status": "ok",
        "all_verified": bool(all_ok),
        "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
        "tradingview_parity": tv_reports,
        "datastore_invariants": datastore_reports,
    }
    with _CACHE_LOCK:
        _PARITY_CACHE = (now, payload)
    return jsonify(payload)


# ==============================================================================
# HTML STUDIO TEMPLATE
# ==============================================================================
HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>LBR & Shannon Quantitative Screener & Playbook Studio (v8.2)</title>
<script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #080c14;
    --panel: #0e1420;
    --panel2: #121a29;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --pos: #10b981;
    --neg: #ef4444;
    --warn: #f59e0b;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    height: 100%; width: 100%; overflow: hidden;
    background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 12px;
  }
  .app-shell {
    display: flex; flex-direction: column; height: 100vh; width: 100vw;
  }
  .topbar {
    display: flex; align-items: center; justify-content: space-between;
    padding: 7px 12px; background: #0b101b; border-bottom: 1px solid var(--border);
    gap: 10px; flex-wrap: wrap; min-height: 44px;
  }
  .brand { display: flex; align-items: center; gap: 8px; font-weight: 800; font-size: 13px; color: #fff; white-space: nowrap; }
  .port-pill { background: rgba(56,189,248,0.16); color: var(--accent); border: 1px solid rgba(56,189,248,0.4); font-size: 10px; font-weight: 800; padding: 2px 7px; border-radius: 4px; }
  .controls-row { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
  select, input[type="text"] {
    background: #131c2e; color: #e2e8f0; border: 1px solid #26354d; border-radius: 5px;
    padding: 4px 8px; font-size: 11px; outline: none;
  }
  .seg-group { display: inline-flex; background: #0d1320; border: 1px solid #26354d; border-radius: 5px; overflow: hidden; }
  .seg-btn {
    background: transparent; color: var(--muted); border: none; padding: 4px 9px; font-size: 11px; font-weight: 700; cursor: pointer;
    border-right: 1px solid #1e293b;
  }
  .seg-btn:last-child { border-right: none; }
  .seg-btn.active { background: #1d4ed8; color: #fff; }
  .btn {
    background: #162236; color: #e2e8f0; border: 1px solid #2b3c58; border-radius: 5px;
    padding: 4px 9px; font-size: 11px; font-weight: 700; cursor: pointer;
  }
  .btn:hover { background: #1e2e49; }
  .btn-pos { background: rgba(16,185,129,0.16); color: #34d399; border-color: rgba(16,185,129,0.45); }

  /* Main Workspace */
  .main-grid {
    flex: 1; display: grid; grid-template-columns: 1fr 445px; min-height: 0; overflow: hidden;
  }
  .left-center-col {
    display: flex; flex-direction: column; min-width: 0; min-height: 0; border-right: 1px solid var(--border);
  }
  /* Center Chart + 3/10 Osc */
  .chart-section {
    flex: 1.25; min-height: 280px; display: flex; flex-direction: column; background: #080c14; border-bottom: 1px solid var(--border); position: relative;
  }
  .chart-toolbar {
    display: flex; align-items: center; justify-content: space-between; padding: 5px 10px;
    background: #0b111d; border-bottom: 1px solid var(--border); gap: 8px; flex-wrap: wrap;
  }
  .chart-title-block { display: flex; align-items: center; gap: 8px; }
  .sym-big { font-size: 15px; font-weight: 900; color: #fff; }
  .badge { font-size: 10px; font-weight: 800; padding: 2px 6px; border-radius: 4px; border: 1px solid transparent; white-space: nowrap; }
  .badge-conv3 { background: rgba(16,185,129,0.18); color: #34d399; border-color: rgba(16,185,129,0.45); }
  .badge-conv2 { background: rgba(245,158,11,0.18); color: #fbbf24; border-color: rgba(245,158,11,0.45); }
  .badge-conv1 { background: rgba(148,163,184,0.14); color: #94a3b8; border-color: rgba(148,163,184,0.3); }
  .badge-purple { background: rgba(168,85,247,0.2); color: #d8b4fe; border-color: rgba(168,85,247,0.5); }
  .badge-bear { background: rgba(239,68,68,0.18); color: #f87171; border-color: rgba(239,68,68,0.45); }
  .badge-bull { background: rgba(16,185,129,0.18); color: #34d399; border-color: rgba(16,185,129,0.45); }

  .chart-toggles { display: flex; align-items: center; gap: 8px; font-size: 10.5px; color: var(--muted); flex-wrap: wrap; }
  .chart-toggles label { display: inline-flex; align-items: center; gap: 3px; cursor: pointer; }
  #price_chart_div { flex: 1; min-height: 180px; width: 100%; position: relative; }
  #osc_chart_header {
    display: flex; align-items: center; justify-content: space-between; padding: 2px 10px;
    background: #0b101b; border-top: 1px solid #1a2335; font-size: 10px; color: var(--muted);
  }
  #osc_chart_div { height: 115px; width: 100%; }

  /* Screener Pane (Bottom) */
  .screener-section {
    flex: 0.95; min-height: 210px; display: flex; flex-direction: column; background: var(--panel); overflow: hidden;
  }
  .preset-bar {
    display: flex; align-items: center; justify-content: space-between; padding: 5px 8px;
    background: #0b111d; border-bottom: 1px solid var(--border); gap: 6px; flex-wrap: wrap;
  }
  .preset-chips { display: flex; align-items: center; gap: 4px; flex-wrap: wrap; }
  .preset-chip {
    background: #131b2b; color: #cbd5e1; border: 1px solid #26354d; border-radius: 4px;
    padding: 3px 7px; font-size: 10.5px; font-weight: 700; cursor: pointer;
  }
  .preset-chip.active { background: #0284c7; color: #fff; border-color: #38bdf8; }
  .table-wrap { flex: 1; overflow: auto; }
  table.sc-table { width: 100%; border-collapse: collapse; font-size: 11px; }
  table.sc-table th {
    position: sticky; top: 0; background: #0d1524; color: #94a3b8; font-weight: 800; font-size: 10px;
    text-transform: uppercase; letter-spacing: 0.3px; padding: 6px 7px; text-align: left; border-bottom: 1px solid #26354d;
    cursor: pointer; white-space: nowrap; z-index: 2;
  }
  table.sc-table th:hover { color: #fff; }
  table.sc-table td {
    padding: 5px 7px; border-bottom: 1px solid #162032; white-space: nowrap;
  }
  table.sc-table tr { cursor: pointer; }
  table.sc-table tbody tr:hover { background: #162238; }
  table.sc-table tbody tr.selected-row { background: rgba(56,189,248,0.16); }

  /* Right Pane: 9-Row Dashboard + MTF Matrix + Reference */
  .right-col {
    display: flex; flex-direction: column; min-height: 0; background: #0a0f1a; overflow-y: auto;
    padding: 8px; gap: 8px;
  }
  .card {
    background: var(--panel2); border: 1px solid var(--border); border-radius: 7px; overflow: hidden; flex-shrink: 0;
  }
  .card-hdr {
    display: flex; align-items: center; justify-content: space-between;
    padding: 6px 10px; background: #162033; border-bottom: 1px solid var(--border);
    font-weight: 800; font-size: 11.5px; color: #fff;
  }
  table.dash-table { width: 100%; border-collapse: collapse; font-size: 11px; }
  table.dash-table td {
    padding: 5px 8px; border-bottom: 1px solid #1b263b; vertical-align: top; line-height: 1.35;
  }
  table.dash-table td.dk {
    width: 112px; color: #94a3b8; font-weight: 700; font-size: 10.5px; background: #0f1624;
  }
  table.dash-table td.dv {
    white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px;
  }
  .tone-pos { color: #34d399; }
  .tone-neg { color: #f87171; }
  .tone-warn { color: #fbbf24; }
  .tone-info { color: #38bdf8; }
  .tone-neutral { color: #e2e8f0; }
  .tone-muted { color: #94a3b8; }

  .mtf-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 5px; padding: 8px; }
  .mtf-cell {
    background: #0d1422; border: 1px solid #1e293b; border-radius: 5px; padding: 5px 6px; cursor: pointer;
  }
  .mtf-cell.active-tf { border-color: #38bdf8; background: rgba(56,189,248,0.1); }
  .mtf-tf-lbl { font-size: 10px; font-weight: 800; color: var(--muted); display: flex; justify-content: space-between; }
  .mtf-val { font-size: 11px; font-weight: 800; margin-top: 2px; }
  .mtf-sub { font-size: 9.5px; color: var(--muted); margin-top: 2px; }
  .shannon-box { padding: 7px 10px; border-top: 1px solid #1e293b; font-size: 11px; line-height: 1.4; }
  .td-body { padding: 8px 10px; font-size: 11px; line-height: 1.42; display: flex; flex-direction: column; gap: 6px; }
  .td-factors { display: flex; flex-wrap: wrap; gap: 4px; }
  .td-tag { background: #172236; border: 1px solid #2b3c58; border-radius: 4px; padding: 1px 6px; font-size: 10px; font-weight: 700; color: #cbd5e1; }
  .td-levels { display: grid; grid-template-columns: repeat(2, 1fr); gap: 4px 8px; background: #0c121e; border: 1px solid #1e293b; border-radius: 5px; padding: 6px 8px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 10.5px; }
  .td-check { background: #0d1422; border-left: 3px solid #334155; border-radius: 4px; padding: 5px 8px; font-size: 10.5px; }
  .td-check.bull { border-left-color: #10b981; }
  .td-check.bear { border-left-color: #ef4444; }
  .td-check.avoid { border-left-color: #f59e0b; background: rgba(245,158,11,0.06); }
  .td-check ul { margin: 3px 0 0 14px; }
  .td-check li { margin-bottom: 2px; color: #cbd5e1; }
  .td-outcome { background: rgba(56,189,248,0.07); border: 1px solid rgba(56,189,248,0.35); border-radius: 5px; padding: 6px 8px; font-size: 10.5px; }

  /* Modal for Parity Audit & Playbook Reference */
  .modal-backdrop {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.72); z-index: 50;
    align-items: center; justify-content: center;
  }
  .modal-card {
    width: min(820px, 92vw); max-height: 84vh; overflow-y: auto;
    background: #0f1726; border: 1px solid #334155; border-radius: 8px; padding: 14px;
  }
  .kv-mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
</style>
</head>
<body>
<div class="app-shell">
  <!-- TOP HEADER -->
  <div class="topbar">
    <div class="brand">
      <span>🎯 LBR &amp; Shannon Quantitative Screener &amp; Playbook Studio</span>
      <span class="port-pill">v8.2 / SCREENER v7.2 · PORT 8791</span>
    </div>
    <div class="controls-row">
      <select id="sel_universe" onchange="runScan()">
        <option value="futures">Futures (15 Contracts)</option>
        <option value="etfs">Core Sector &amp; Index ETFs</option>
        <option value="leaders">RS Leaders (Top 150 Stocks)</option>
        <option value="watchlist">User Watchlist Symbols</option>
        <option value="active_stocks">All Active Stocks (~1.8k)</option>
      </select>
      <div class="seg-group" id="tf_btn_group">
        <button class="seg-btn active" onclick="setTimeframe('1D', this)">1D</button>
        <button class="seg-btn" onclick="setTimeframe('240m', this)">240m</button>
        <button class="seg-btn" onclick="setTimeframe('30m', this)">30m</button>
        <button class="seg-btn" onclick="setTimeframe('15m', this)">15m</button>
      </div>
      <div class="seg-group" title="Dashboard &amp; Screener Bar Evaluation Mode">
        <button class="seg-btn active" id="btn_bar0" onclick="setDashSource('bar0')">Bar[0] Current</button>
        <button class="seg-btn" id="btn_bar1" onclick="setDashSource('bar1')">Bar[1] Locked Plan</button>
      </div>
      <div class="seg-group" title="Point-in-Time Historical Daily Close Date (Verify Past Candidates &amp; Next-Day 30m Open)">
        <button class="seg-btn" onclick="stepAsOfDate(-1)" title="Previous Trading Day">◀</button>
        <input type="date" id="inp_asof_date" onchange="onAsOfDateChange()" style="background:#0d1320; color:#38bdf8; border:none; border-right:1px solid #1e293b; padding:3px 6px; font-size:11px; font-weight:700; outline:none;">
        <button class="seg-btn" onclick="stepAsOfDate(1)" title="Next Trading Day">▶</button>
        <button class="seg-btn active" id="btn_date_latest" onclick="clearAsOfDate()">Latest</button>
      </div>
      <input type="text" id="txt_symbol_jump" placeholder="Jump ticker (e.g. NQ=F, NVDA)" style="width:155px;" onkeydown="if(event.key==='Enter') jumpToTicker()">
      <button class="btn" onclick="jumpToTicker()">Load</button>
      <button class="btn btn-pos" id="btn_parity_audit" onclick="openParityModal()">✔ Parity Audit</button>
      <button class="btn" onclick="openPlaybookRefModal()">📖 Playbook Manual</button>
      <button class="btn" onclick="runScan(true)" title="Re-run screen across universe">↻ Scan</button>
    </div>
  </div>

  <!-- MAIN 3-PANE WORKSPACE -->
  <div class="main-grid">
    <!-- LEFT/CENTER: CHART + 10-COLUMN SCREENER -->
    <div class="left-center-col">
      <!-- CENTER CHART + 3/10 OSCILLATOR -->
      <div class="chart-section">
        <div class="chart-toolbar">
          <div class="chart-title-block">
            <span class="sym-big" id="hdr_symbol">NQ=F</span>
            <span class="badge badge-conv3" id="hdr_pb_badge">Loading...</span>
            <span class="badge badge-conv2" id="hdr_conv_badge">--</span>
            <span class="badge badge-conv1" id="hdr_td_badge">Trend Day: --</span>
            <span class="badge" id="hdr_asof_badge" style="display:none; background:rgba(56,189,248,0.16); color:#38bdf8; border-color:rgba(56,189,248,0.45); cursor:pointer;" onclick="clearAsOfDate()">📅 Past Date (Latest ×)</span>
            <span class="badge" id="hdr_inspect_badge" style="display:none; background:#1e293b; color:#fbbf24; border-color:#fbbf24; cursor:pointer;" onclick="resetInspectLatest()">🔍 Historical Bar (Reset ×)</span>
          </div>
          <div class="chart-toggles">
            <label><input type="checkbox" id="chk_mas" checked onchange="redrawOverlays()"> 5SMA/20EMA/50SMA</label>
            <label><input type="checkbox" id="chk_kc" checked onchange="redrawOverlays()"> Keltner ±2 ATR</label>
            <label><input type="checkbox" id="chk_vwap" checked onchange="redrawOverlays()"> VWAP / POC</label>
            <label><input type="checkbox" id="chk_targets" checked onchange="redrawOverlays()"> Entry/Stop/T1/T2</label>
            <label><input type="checkbox" id="chk_3bt" checked onchange="redrawOverlays()"> 3BT Box</label>
            <label><input type="checkbox" id="chk_markers" checked onchange="redrawOverlays()"> Signal Markers</label>
            <button class="btn" style="padding:2px 6px; font-size:10px;" onclick="fitYAxisToCurrentPrice(currentSymbolData && currentSymbolData.bars, false)">↕ Reset Y</button>
            <button class="btn" style="padding:2px 6px; font-size:10px;" onclick="fitYAxisToCurrentPrice(currentSymbolData && currentSymbolData.bars, true)">↔ Fit All</button>
          </div>
        </div>
        <div id="price_chart_div"></div>
        <div id="osc_chart_header">
          <span><b>Linda Raschke 3/10 Oscillator</b> · Fast: <span style="color:#38bdf8;">SMA(3)-SMA(10)</span> · Slow: <span style="color:#f59e0b;">SMA(16)</span></span>
          <span id="osc_readout_lbl">Pinball RSI(3): -- · TP Metric: -- · Click any candle to inspect its 9-Row Plan</span>
        </div>
        <div id="osc_chart_div"></div>
      </div>

      <!-- BOTTOM SCREENER PANE -->
      <div class="screener-section">
        <div class="preset-bar">
          <div class="preset-chips" id="preset_chips">
            <button class="preset-chip active" data-preset="all" onclick="setPreset('all', this)">All <span id="cnt_all">0</span></button>
            <button class="preset-chip" data-preset="trend_day_likely" onclick="setPreset('trend_day_likely', this)" style="border-color:rgba(245,158,11,0.55); color:#fde68a;">🔥 Trend Day Likely <span id="cnt_trend_day_likely">0</span></button>
            <button class="preset-chip" data-preset="high_conv" onclick="setPreset('high_conv', this)">★★★ High <span id="cnt_high_conv">0</span></button>
            <button class="preset-chip" data-preset="coiled_breakout" onclick="setPreset('coiled_breakout', this)">Coils (±3) <span id="cnt_coiled_breakout">0</span></button>
            <button class="preset-chip" data-preset="pullback_buy" onclick="setPreset('pullback_buy', this)">Pullbacks (+2..6) <span id="cnt_pullback_buy">0</span></button>
            <button class="preset-chip" data-preset="div_310" onclick="setPreset('div_310', this)">3/10 Div (±8) <span id="cnt_div_310">0</span></button>
            <button class="preset-chip" data-preset="sma5_cross" onclick="setPreset('sma5_cross', this)">5-SMA (±4/5) <span id="cnt_sma5_cross">0</span></button>
            <button class="preset-chip" data-preset="trap_impulse" onclick="setPreset('trap_impulse', this)">Traps/Purple (±6/7) <span id="cnt_trap_impulse">0</span></button>
            <button class="preset-chip" data-preset="z_day_climax" onclick="setPreset('z_day_climax', this)">Z-Day/18B (-10/±9) <span id="cnt_z_day_climax">0</span></button>
            <button class="preset-chip" data-preset="stage4_short" onclick="setPreset('stage4_short', this)">Stage 4 Shorts <span id="cnt_stage4_short">0</span></button>
            <button class="preset-chip" data-preset="pre_close_345" onclick="setPreset('pre_close_345', this)">3:45PM Pass <span id="cnt_pre_close_345">0</span></button>
            <button class="preset-chip" data-preset="opening_vwap_10am" onclick="setPreset('opening_vwap_10am', this)">10AM Open/VWAP <span id="cnt_opening_vwap_10am">0</span></button>
          </div>
          <div style="display:flex; align-items:center; gap:6px;">
            <input type="text" id="txt_filter_rows" placeholder="Filter table..." style="width:120px; padding:2px 6px;" oninput="renderScreenerTable()">
            <span id="scan_status_lbl" style="font-size:10px; color:var(--muted);">Ready</span>
          </div>
        </div>
        <div class="table-wrap">
          <table class="sc-table">
            <thead>
              <tr>
                <th onclick="sortTable('symbol')">Symbol</th>
                <th onclick="sortTable('trendDayScore')">Trend Day %</th>
                <th onclick="sortTable('convTier')">01. Conv</th>
                <th onclick="sortTable('stageCode')">02. Stage</th>
                <th onclick="sortTable('pbID')">03. Playbook</th>
                <th onclick="sortTable('contractScore')">04. Coil</th>
                <th onclick="sortTable('dist50ATR')">05. 50ATR</th>
                <th onclick="sortTable('preCloseAction')">06. 3:45PM</th>
                <th onclick="sortTable('ema20')">07. 20EMA</th>
                <th onclick="sortTable('volRatio')">08. VolR</th>
                <th onclick="sortTable('high')">09. High Trig</th>
                <th onclick="sortTable('low')">10. Low Trig</th>
                <th onclick="sortTable('tpMetric')">TP</th>
                <th onclick="sortTable('pinballRSI')">PinRSI</th>
                <th>T1 / T2</th>
                <th onclick="sortTable('nextReturnPct')">Next-Day 30m Open / T+1 Outcome</th>
                <th>Reason Tags</th>
              </tr>
            </thead>
            <tbody id="screener_tbody"></tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- RIGHT PANE: TREND DAY & 30M OPEN PLAN + 9-ROW DASHBOARD + SHANNON MTF MATRIX -->
    <div class="right-col">
      <div class="card" id="trend_day_card">
        <div class="card-hdr">
          <span id="td_card_title">🔥 Trend-Day Likelihood &amp; 30m Open Plan</span>
          <span id="td_score_badge" class="badge">--</span>
        </div>
        <div class="td-body" id="td_card_body">Select a ticker to inspect Trend-Day probability and First-30m instructions...</div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <span id="dash_card_title">🎯 LBR v8.2 Playbook Dashboard</span>
          <span id="dash_pb_num" style="font-size:10px; color:var(--accent);">--</span>
        </div>
        <table class="dash-table">
          <tbody id="dash_tbody"></tbody>
        </table>
      </div>

      <div class="card">
        <div class="card-hdr">
          <span>🔀 Brian Shannon Multi-Timeframe Alignment</span>
          <span id="mtf_bias_badge" class="badge">--</span>
        </div>
        <div class="mtf-grid" id="mtf_grid"></div>
        <div class="shannon-box" id="shannon_guidance_box">Loading MTF analysis...</div>
      </div>

      <div class="card">
        <div class="card-hdr">
          <span>📚 Active Playbook Rule &amp; Statistical Edge</span>
          <span id="pb_dir_badge" class="badge">--</span>
        </div>
        <div style="padding:8px 10px; line-height:1.45; font-size:11px;" id="pb_edge_box">--</div>
      </div>
    </div>
  </div>
</div>

<!-- PARITY AUDIT MODAL -->
<div class="modal-backdrop" id="parity_modal" onclick="if(event.target===this) this.style.display='none'">
  <div class="modal-card">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <strong style="font-size:14px;">✔ TradingView Parity &amp; 4 Mathematical Invariants Audit</strong>
      <button class="btn" onclick="document.getElementById('parity_modal').style.display='none'">Close ×</button>
    </div>
    <div id="parity_body" class="kv-mono" style="white-space:pre-wrap; line-height:1.5;">Loading audit...</div>
  </div>
</div>

<!-- PLAYBOOK REFERENCE MODAL -->
<div class="modal-backdrop" id="manual_modal" onclick="if(event.target===this) this.style.display='none'">
  <div class="modal-card">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <strong style="font-size:14px;">📖 LBR &amp; Brian Shannon System v8.2 Reference Playbooks</strong>
      <button class="btn" onclick="document.getElementById('manual_modal').style.display='none'">Close ×</button>
    </div>
    <div style="font-size:11.5px; line-height:1.5; display:flex; flex-direction:column; gap:8px;">
      <div><b>pbID ±9 — 18-Bar Climax Reversal:</b> Run ≥ 18 closes on one side of 5-SMA followed by first cross back. Trade 2-day reversal in direction of cross.</div>
      <div><b>pbID ±8 — 2-Trough 3/10 Oscillator Divergence:</b> Undercut/test 18-bar extreme while 3/10 Fast holds higher (≥ 3 bars separation) and Slow/Fast hook up. 92%-100% reach 5-SMA; 58%-71% reach 20-EMA magnet.</div>
      <div><b>pbID ±7 — Purple Impulse Bar (IMPULSE_KC):</b> Wide-range close outside 20-EMA ± 2.0 ATR with new 20-bar 3/10 Fast high/low. Price=Time: wait for 3 overlapping intraday bars above/below VWAP before adding.</div>
      <div><b>pbID ±6 — Failed 3BT Spring / Upthrust Trap:</b> 3BT broke one side on Bar[1] and reversed to close outside the opposite 3BT extreme on Bar[0]. 65%-80.4% follow-through.</div>
      <div><b>pbID ±4 / ±5 — 5-SMA First Cross After 7-17 Bar Run:</b> 62.1%-68.6% reclaim back across 5-SMA within 3 bars (pbID ±5 adds Taylor or Coil confluence).</div>
      <div><b>pbID -10 — Z-Day Climax Consolidation Scalp (WRB):</b> Wide-Range Bar (≥ 1.35x ATR, ≥55% body, top/bot 25% close). 86.8%-92.6% next-bar range contraction; scalp AM flush &amp; reclaim of prior low/VWAP only.</div>
      <div><b>pbID ±3 — Unstretched Coiled Breakout (NR7 / ID / NR4 / 3BT):</b> 67%-83.5% range expansion. Option A: Protected VWAP Reclaim while holding &gt; Yest Low; Option B: Buy &gt; Yest High. Hold 2-3D only if 3:45 PM closes Top 25%.</div>
      <div><b>pbID ±2 — Pullback Buy / Bounce Short:</b> Pinball RSI(3) &lt; 30 above 20-EMA (66.5% win rate), exact 2-day Taylor pullback, Taylor Retry, 5-Finger 2-ROC Div, or 3/10 Trend Hook. Morning fades (&lt; 12:00 ET) for shorts.</div>
      <div><b>pbID 0 — Hard Exhaustion Gatekeeper:</b> Suppresses new ±3, ±2, ±1 trades whenever run ≥ 7 bars on 5-SMA, |50-SMA ATR dist| &gt; 2.5, or trend aligned with TP ≥ 55.</div>
    </div>
  </div>
</div>

<script>
let currentSymbol = 'NQ=F';
let currentTf = '1D';
let currentDashSource = 'bar0';
let currentPreset = 'all';
let currentAsOfDate = '';
let availableDates = [];
let currentRows = [];
let sortCol = 'scanRank';
let sortAsc = false;
let currentSymbolData = null;
let priceChart = null;
let oscChart = null;
let candleSeries = null;
let overlaySeries = [];
let oscFastSeries = null;
let oscSlowSeries = null;
let isSyncingCrosshair = false;

function syncAsOfDateUI(activeDate) {
  const inp = document.getElementById('inp_asof_date');
  const latestBtn = document.getElementById('btn_date_latest');
  const asofBadge = document.getElementById('hdr_asof_badge');
  if (inp) {
    if (availableDates.length > 0) {
      inp.min = availableDates[0];
      inp.max = availableDates[availableDates.length - 1];
    }
    inp.value = currentAsOfDate || activeDate || (availableDates.length ? availableDates[availableDates.length - 1] : '');
  }
  const isHist = Boolean(currentAsOfDate);
  if (latestBtn) latestBtn.classList.toggle('active', !isHist);
  if (asofBadge) {
    asofBadge.style.display = isHist ? 'inline-block' : 'none';
    if (isHist) asofBadge.textContent = `📅 As Of ${currentAsOfDate} (Reset Latest ×)`;
  }
}

function onAsOfDateChange() {
  const inp = document.getElementById('inp_asof_date');
  const val = (inp && inp.value) ? inp.value.trim() : '';
  const latest = availableDates.length ? availableDates[availableDates.length - 1] : '';
  currentAsOfDate = (val && val !== latest) ? val : '';
  syncAsOfDateUI();
  runScan();
  loadSymbol(currentSymbol);
}

function stepAsOfDate(dir) {
  if (!availableDates || availableDates.length === 0) return;
  const curTarget = currentAsOfDate || (document.getElementById('inp_asof_date').value || availableDates[availableDates.length - 1]);
  let idx = availableDates.indexOf(curTarget);
  if (idx < 0) {
    idx = availableDates.findIndex(d => d >= curTarget);
    if (idx < 0) idx = availableDates.length - 1;
  }
  const nextIdx = Math.max(0, Math.min(availableDates.length - 1, idx + dir));
  const nextDate = availableDates[nextIdx];
  const latest = availableDates[availableDates.length - 1];
  currentAsOfDate = (nextDate === latest) ? '' : nextDate;
  syncAsOfDateUI();
  runScan();
  loadSymbol(currentSymbol);
}

function clearAsOfDate() {
  currentAsOfDate = '';
  syncAsOfDateUI();
  runScan();
  loadSymbol(currentSymbol);
}

function setTimeframe(tf, btn) {
  currentTf = tf;
  document.querySelectorAll('#tf_btn_group .seg-btn').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  runScan();
  loadSymbol(currentSymbol);
}

function setDashSource(mode) {
  currentDashSource = mode;
  document.getElementById('btn_bar0').classList.toggle('active', mode === 'bar0');
  document.getElementById('btn_bar1').classList.toggle('active', mode === 'bar1');
  runScan();
  loadSymbol(currentSymbol);
}

function setPreset(p, btn) {
  currentPreset = p;
  document.querySelectorAll('#preset_chips .preset-chip').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  if (p === 'trend_day_likely') {
    sortCol = 'trendDayScore';
    sortAsc = false;
  } else if (sortCol === 'trendDayScore') {
    sortCol = 'scanRank';
    sortAsc = false;
  }
  renderScreenerTable();
}

function jumpToTicker() {
  const val = (document.getElementById('txt_symbol_jump').value || '').trim().toUpperCase();
  if (!val) return;
  loadSymbol(val);
}

function runScan(forceReload = false) {
  const uni = document.getElementById('sel_universe').value;
  document.getElementById('scan_status_lbl').textContent = 'Scanning...';
  const asofQ = currentAsOfDate ? `&as_of_date=${encodeURIComponent(currentAsOfDate)}` : '';
  const scanUrl = `/api/scan?universe=${uni}&tf=${currentTf}&dash_source=${currentDashSource}&preset=all${asofQ}`;
  const req = forceReload
    ? fetch('/api/reload_dataset', { method: 'POST' }).then(() => fetch(scanUrl))
    : fetch(scanUrl);
  req.then(r => r.json()).then(d => {
    currentRows = d.rows || [];
    if (Array.isArray(d.available_dates) && d.available_dates.length > 0) {
      availableDates = d.available_dates;
    }
    syncAsOfDateUI(d.active_date || '');
    const s = d.summary || {};
    Object.keys(s).forEach(k => {
      const el = document.getElementById(`cnt_${k}`);
      if (el) el.textContent = s[k];
    });
    document.getElementById('cnt_all').textContent = s.total || currentRows.length;
    const dateTag = d.active_date ? ` · ${d.active_date}` : '';
    document.getElementById('scan_status_lbl').textContent = `${currentRows.length} syms${dateTag} (${d.elapsed_ms || 0}ms)`;
    renderScreenerTable();
    if (currentRows.length > 0 && (!currentSymbol || !currentRows.some(r => r.symbol === currentSymbol))) {
      loadSymbol(currentRows[0].symbol);
    }
  });
}

function sortTable(col) {
  if (sortCol === col) {
    sortAsc = !sortAsc;
  } else {
    sortCol = col;
    sortAsc = (col === 'symbol');
  }
  renderScreenerTable();
}

function filterRowsClient(rows) {
  const p = currentPreset;
  let out = rows;
  if (p === 'trend_day_likely') out = rows.filter(r => (r.trendDayScore || 0) >= 60 && r.pbID !== -10);
  else if (p === 'high_conv') out = rows.filter(r => r.convTier === 3 && r.pbID !== 0);
  else if (p === 'coiled_breakout') out = rows.filter(r => Math.abs(r.pbID) === 3 || (r.contractScore >= 1 && [5,-5,6,-6].includes(r.pbID)));
  else if (p === 'pullback_buy') out = rows.filter(r => [2,4,5,6].includes(r.pbID) && r.convTier >= 2);
  else if (p === 'div_310') out = rows.filter(r => Math.abs(r.pbID) === 8);
  else if (p === 'sma5_cross') out = rows.filter(r => [4,-4,5,-5].includes(r.pbID));
  else if (p === 'trap_impulse') out = rows.filter(r => [6,-6,7,-7].includes(r.pbID));
  else if (p === 'z_day_climax') out = rows.filter(r => [-10,9,-9].includes(r.pbID));
  else if (p === 'stage4_short') out = rows.filter(r => r.stageCode <= -1 && r.pbID <= -2 && r.pbID >= -9);
  else if (p === 'pre_close_345') out = rows.filter(r => r.preCloseAction !== 0 && r.convTier === 3);
  else if (p === 'opening_vwap_10am') out = rows.filter(r => ['OPEN_DRIVE','OPEN_TEST_REJECT'].includes(r.openingType) || (Math.abs(r.pbID) >= 2 && r.convTier >= 2));

  const q = (document.getElementById('txt_filter_rows').value || '').trim().toUpperCase();
  if (q) {
    out = out.filter(r => r.symbol.toUpperCase().includes(q) || (r.pbShort||'').toUpperCase().includes(q) || (r.reasonTag||'').toUpperCase().includes(q) || (r.trendDayTier||'').toUpperCase().includes(q));
  }
  return [...out].sort((a, b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (typeof va === 'string') return sortAsc ? va.localeCompare(vb||'') : (vb||'').localeCompare(va);
    va = va == null ? -999999 : va;
    vb = vb == null ? -999999 : vb;
    return sortAsc ? va - vb : vb - va;
  });
}

function fmtStage(s) {
  if (s === 2) return '<span class="tone-pos"><b>2 (Stg2 Bull)</b></span>';
  if (s === -4) return '<span class="tone-neg"><b>-4 (Stg4 Bear)</b></span>';
  if (s === 1) return '<span class="tone-info">1 (LBR Bull)</span>';
  if (s === -1) return '<span class="tone-warn">-1 (LBR Bear)</span>';
  return '<span class="tone-muted">0 (Chop)</span>';
}

function fmtConv(c, pb) {
  if (pb === -10) return '<span class="badge badge-conv2">⚠️ Z-DAY</span>';
  if (c === 3) return '<span class="badge badge-conv3">★★★ HIGH</span>';
  if (c === 2) return '<span class="badge badge-conv2">★★☆ MED</span>';
  return '<span class="badge badge-conv1">★☆☆ LOW</span>';
}

function fmtTrendDay(r) {
  const sc = r.trendDayScore != null ? r.trendDayScore : 0;
  const bias = r.trendDayBias || 'BOTH';
  const bCls = bias === 'BULL' ? 'tone-pos' : bias === 'BEAR' ? 'tone-neg' : 'tone-info';
  if (r.pbID === -10) return `<span class="badge badge-conv1">❄️ ${sc} Z-DAY</span>`;
  if (sc >= 75) return `<span class="badge badge-conv3">🔥 ${sc} A+</span> <span class="${bCls}" style="font-size:10px;font-weight:800;">${bias}</span>`;
  if (sc >= 60) return `<span class="badge badge-conv2">⚡ ${sc} HIGH</span> <span class="${bCls}" style="font-size:10px;font-weight:800;">${bias}</span>`;
  if (sc >= 45) return `<span class="tone-neutral">${sc} MOD</span>`;
  return `<span class="tone-muted">${sc}</span>`;
}

function fmtNext30mCol(r) {
  if (r.nextDayType) {
    const ret = r.nextReturnPct != null ? `${r.nextReturnPct >= 0 ? '+' : ''}${r.nextReturnPct.toFixed(2)}%` : '';
    const exp = r.nextRangeExpRatio != null ? `${r.nextRangeExpRatio.toFixed(2)}x` : '';
    const cls = r.nextDayType.includes('BULL') ? 'tone-pos' : r.nextDayType.includes('BEAR') ? 'tone-neg' : 'tone-muted';
    const m30 = r.nextDay30mStatus ? `<span style="color:#94a3b8;">${r.nextDay30mStatus}</span> · ` : '';
    return `${m30}<span class="${cls}"><b>${r.nextDayType}</b> (${ret}, ${exp})</span>`;
  }
  return `<span style="color:#94a3b8; font-size:10px;">${r.open30mSummary || '—'}</span>`;
}

function fmtCoil(c) {
  const m = {4:'4 NR7', 3:'3 ID', 2:'2 NR4', 1:'1 3BT', 0:'—'};
  return `<span class="${c>=3?'tone-pos':c>=1?'tone-info':'tone-muted'}">${m[c]||'—'}</span>`;
}

function fmtPreClose(p) {
  if (p === 1) return '<span class="tone-pos"><b>+1 BuyBO</b></span>';
  if (p === 2) return '<span class="tone-pos">+2 BuyDip</span>';
  if (p === -1) return '<span class="tone-neg"><b>-1 ShortBO</b></span>';
  if (p === -2) return '<span class="tone-neg">-2 ShortBnc</span>';
  return '<span class="tone-muted">0</span>';
}

function renderScreenerTable() {
  const tbody = document.getElementById('screener_tbody');
  const rows = filterRowsClient(currentRows);
  tbody.innerHTML = rows.map(r => {
    const cls = r.symbol === currentSymbol ? 'selected-row' : '';
    const pbCls = Math.abs(r.pbID) === 7 ? 'tone-info' : r.pbID > 0 ? 'tone-pos' : r.pbID < 0 ? 'tone-neg' : 'tone-muted';
    const d50Cls = Math.abs(r.dist50ATR) > 2.5 ? 'tone-warn' : 'tone-neutral';
    const tpCls = r.tpMetric < 45 ? 'tone-pos' : r.tpMetric >= 55 ? 'tone-warn' : 'tone-neutral';
    const tgtStr = (r.target1 != null && r.target2 != null) ? `${r.target1} / ${r.target2}` : '—';
    return `<tr class="${cls}" onclick="loadSymbol('${r.symbol}')">
      <td><strong style="color:#fff;">${r.symbol}</strong></td>
      <td>${fmtTrendDay(r)}</td>
      <td>${fmtConv(r.convTier, r.pbID)}</td>
      <td>${fmtStage(r.stageCode)}</td>
      <td class="${pbCls}"><b>${r.pbID > 0 ? '+'+r.pbID : r.pbID}</b> · ${r.pbShort}</td>
      <td>${fmtCoil(r.contractScore)}</td>
      <td class="${d50Cls}">${r.dist50ATR >= 0 ? '+' : ''}${r.dist50ATR.toFixed(2)}x</td>
      <td>${fmtPreClose(r.preCloseAction)}</td>
      <td>${r.ema20 != null ? r.ema20 : '—'}</td>
      <td>${r.volRatio.toFixed(2)}x</td>
      <td>${r.high}</td>
      <td>${r.low}</td>
      <td class="${tpCls}">${r.tpMetric}</td>
      <td>${r.pinballRSI}</td>
      <td class="kv-mono">${tgtStr}</td>
      <td>${fmtNext30mCol(r)}</td>
      <td class="tone-muted" style="font-size:10px;">${r.reasonTag}</td>
    </tr>`;
  }).join('');
}

function resetInspectLatest() {
  document.getElementById('hdr_inspect_badge').style.display = 'none';
  loadSymbol(currentSymbol);
}

function loadSymbol(sym, inspectIdx = null) {
  currentSymbol = sym;
  renderScreenerTable();
  const asofQ = currentAsOfDate ? `&as_of_date=${encodeURIComponent(currentAsOfDate)}` : '';
  let url = `/api/symbol?symbol=${encodeURIComponent(sym)}&tf=${currentTf}&dash_source=${currentDashSource}&limit=450${asofQ}`;
  if (inspectIdx !== null) url += `&inspect_idx=${inspectIdx}`;
  fetch(url).then(r => r.json()).then(d => {
    if (d.status !== 'ok') return;
    currentSymbolData = d;
    renderDashboard(d.dashboard, d.playbook_meta);
    if (inspectIdx === null) {
      document.getElementById('hdr_inspect_badge').style.display = 'none';
      renderCharts(d.bars, d.dashboard, true);
      loadMtfMatrix(sym);
    } else {
      document.getElementById('hdr_inspect_badge').style.display = 'inline-block';
      renderCharts(d.bars, d.dashboard, false);
    }
  });
}

function loadMtfMatrix(sym) {
  const asofQ = currentAsOfDate ? `&as_of_date=${encodeURIComponent(currentAsOfDate)}` : '';
  fetch(`/api/mtf_matrix?symbol=${encodeURIComponent(sym)}&dash_source=${currentDashSource}${asofQ}`)
    .then(r => r.json()).then(d => {
      const grid = document.getElementById('mtf_grid');
      const tfs = ['1D', '240m', '30m', '15m'];
      grid.innerHTML = tfs.map(tf => {
        const x = (d.timeframes || {})[tf];
        const act = tf === currentTf ? 'active-tf' : '';
        if (!x) return `<div class="mtf-cell ${act}" onclick="setTimeframe('${tf}')"><div class="mtf-tf-lbl"><span>${tf}</span></div><div class="mtf-val tone-muted">N/A</div></div>`;
        const col = x.pbID > 0 ? 'tone-pos' : x.pbID < 0 ? 'tone-neg' : 'tone-muted';
        const stgLbl = x.stageCode === 2 ? 'Stg2' : x.stageCode === -4 ? 'Stg4' : x.stageCode === 1 ? 'Bull' : x.stageCode === -1 ? 'Bear' : 'Chop';
        return `<div class="mtf-cell ${act}" onclick="setTimeframe('${tf}', Array.from(document.querySelectorAll('#tf_btn_group .seg-btn')).find(b=>b.textContent==='${tf}'))">
          <div class="mtf-tf-lbl"><span>${tf}</span><span>${x.pbID === -10 ? 'Z' : '★'.repeat(x.convTier)}</span></div>
          <div class="mtf-val ${col}">pb ${x.pbID>0?'+'+x.pbID:x.pbID} (${stgLbl})</div>
          <div class="mtf-sub">${x.pbShort}</div>
        </div>`;
      }).join('');
      const g = d.shannon_guidance || {};
      const b = document.getElementById('mtf_bias_badge');
      b.textContent = g.bias || '--';
      b.className = `badge ${g.tone==='pos'?'badge-bull':g.tone==='neg'?'badge-bear':'badge-conv2'}`;
      document.getElementById('shannon_guidance_box').innerHTML = `<b>${g.scenario || ''}</b><br><span style="color:#cbd5e1;">${g.summary || ''}</span>`;
    });
}

function renderTrendDayCard(dash) {
  const badge = document.getElementById('td_score_badge');
  const body = document.getElementById('td_card_body');
  const title = document.getElementById('td_card_title');
  if (!badge || !body) return;

  const sc = dash.trendDayScore != null ? dash.trendDayScore : 0;
  const tier = dash.trendDayTier || '--';
  const bias = dash.trendDayBias || 'BOTH';
  if (title) title.textContent = `🔥 Next-Day Trend Day & 30m Open Focus (${dash.dateStr})`;
  badge.textContent = `${sc}/100 · ${tier} (${bias})`;
  badge.className = `badge ${dash.pbID===-10?'badge-conv1':sc>=75?'badge-conv3':sc>=60?'badge-conv2':'badge-conv1'}`;

  const factorsHtml = (dash.trendDayFactors || []).map(f => `<span class="td-tag">${f}</span>`).join('');
  const plan = dash.open30mPlan || {};
  const bullItems = (plan.bullChecklist || []).map(x => `<li>${x}</li>`).join('');
  const bearItems = (plan.bearChecklist || []).map(x => `<li>${x}</li>`).join('');

  let outcomeHtml = '';
  const nd = dash.nextDayOutcome;
  if (nd) {
    const ndCls = nd.nextDayTone === 'pos' ? 'tone-pos' : nd.nextDayTone === 'neg' ? 'tone-neg' : nd.nextDayTone === 'info' ? 'tone-info' : 'tone-muted';
    const retStr = `${nd.nextReturnPct >= 0 ? '+' : ''}${nd.nextReturnPct}%`;
    outcomeHtml = `
      <div class="td-outcome">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:3px;">
          <b>📆 Next Session T+1 Verification (${nd.nextDateStr})</b>
          <span class="${ndCls}"><b>${nd.nextDayType}</b></span>
        </div>
        <div><b>First 30m Open:</b> <span style="color:#fff;">${nd.next30mStatus || '--'}</span></div>
        <div style="color:#cbd5e1; font-size:10px; margin-top:2px;">${nd.next30mDetails || ''}</div>
        <div class="kv-mono" style="margin-top:3px; color:#94a3b8;">
          Return: <b style="color:#e2e8f0;">${retStr}</b> · Range Exp: <b style="color:#e2e8f0;">${nd.nextRangeExpRatio}x</b> · ATR: <b style="color:#e2e8f0;">${nd.nextRangeATRRatio}x</b> · Close Pos: <b style="color:#e2e8f0;">${nd.nextClosePosPct}%</b>
        </div>
      </div>`;
  }

  body.innerHTML = `
    <div class="td-factors">${factorsHtml}</div>
    <div class="td-levels">
      <div>Prev High: <b style="color:#34d399;">${plan.prevHighStr || '--'}</b></div>
      <div>Prev Low: <b style="color:#f87171;">${plan.prevLowStr || '--'}</b></div>
      <div>Value Area: <b>${plan.prevVALStr || '--'}–${plan.prevVAHStr || '--'}</b></div>
      <div>POC Magnet: <b style="color:#fbbf24;">${plan.prevPOCStr || '--'}</b></div>
      <div>5D Sw High: <b>${plan.swingHigh5Str || '--'}</b></div>
      <div>5D Sw Low: <b>${plan.swingLow5Str || '--'}</b></div>
    </div>
    <div class="td-check bull">
      <b class="tone-pos">🟢 First 30m (9:30–10:00 ET) Bull Drive Triggers (&gt; ${plan.prevHighStr || '--'}):</b>
      <ul>${bullItems}</ul>
    </div>
    <div class="td-check bear">
      <b class="tone-neg">🔴 First 30m (9:30–10:00 ET) Bear Drive Triggers (&lt; ${plan.prevLowStr || '--'}):</b>
      <ul>${bearItems}</ul>
    </div>
    <div class="td-check avoid">
      <b class="tone-warn">⛔ 10:00 AM Stand-Down Rule (Open Auction Filter):</b>
      <div style="color:#fde68a; margin-top:2px;">${plan.avoidRule || ''}</div>
    </div>
    ${outcomeHtml}
  `;
}

function renderDashboard(dash, meta) {
  if (!dash) return;
  document.getElementById('hdr_symbol').textContent = `${dash.symbol} (${dash.tf})`;
  const pbB = document.getElementById('hdr_pb_badge');
  pbB.textContent = `pbID ${dash.pbID > 0 ? '+'+dash.pbID : dash.pbID} · ${dash.pbShort}`;
  pbB.className = `badge ${Math.abs(dash.pbID)===7?'badge-purple':dash.pbID>0?'badge-bull':dash.pbID<0?'badge-bear':'badge-conv1'}`;
  const cB = document.getElementById('hdr_conv_badge');
  cB.textContent = dash.convStr;
  cB.className = `badge ${dash.pbID===-10?'badge-conv2':dash.convTier===3?'badge-conv3':dash.convTier===2?'badge-conv2':'badge-conv1'}`;
  const tdB = document.getElementById('hdr_td_badge');
  if (tdB) {
    const tdSc = dash.trendDayScore != null ? dash.trendDayScore : '--';
    tdB.textContent = `Trend Day: ${tdSc}/100 (${dash.trendDayTier || '--'})`;
    tdB.className = `badge ${dash.pbID===-10?'badge-conv1':tdSc>=75?'badge-conv3':tdSc>=60?'badge-conv2':'badge-conv1'}`;
  }

  renderTrendDayCard(dash);

  document.getElementById('dash_card_title').textContent = `🎯 LBR v8.2 (${dash.symbol} ${dash.tf})`;
  document.getElementById('dash_pb_num').textContent = `${dash.pbNum || ''} · ${dash.dateStr}`;
  document.getElementById('dash_tbody').innerHTML = (dash.rows || []).map(r => `
    <tr>
      <td class="dk">${r.key}</td>
      <td class="dv tone-${r.tone || 'neutral'}">${r.val}</td>
    </tr>
  `).join('');

  document.getElementById('osc_readout_lbl').textContent =
    `Pinball RSI(3): ${dash.pinballRSI} · TP Metric: ${dash.tpMetric} · 50ATR: ${dash.dist50ATR >= 0 ? '+' : ''}${dash.dist50ATR}x · Click any candle to inspect`;

  const pbDir = document.getElementById('pb_dir_badge');
  pbDir.textContent = dash.pbDirection || 'NONE';
  pbDir.className = `badge ${dash.pbID>0?'badge-bull':dash.pbID<0?'badge-bear':'badge-conv1'}`;
  document.getElementById('pb_edge_box').innerHTML = `
    <div><b>${(meta && meta.name) || dash.pbName}</b></div>
    <div style="color:#cbd5e1; margin-top:4px;"><b>Statistical Edge:</b> ${(meta && meta.edge) || dash.pbEdge}</div>
    <div style="color:#38bdf8; margin-top:4px;"><b>Optimal Window:</b> ${(meta && meta.window) || '--'}</div>
  `;
}

function ensureCharts() {
  const pDiv = document.getElementById('price_chart_div');
  const oDiv = document.getElementById('osc_chart_div');
  if (!priceChart) {
    priceChart = LightweightCharts.createChart(pDiv, {
      layout: { background: { color: '#080c14' }, textColor: '#94a3b8' },
      grid: { vertLines: { color: '#111827' }, horzLines: { color: '#111827' } },
      crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
      timeScale: { borderColor: '#1e293b', timeVisible: true, secondsVisible: false, rightOffset: 14 },
      rightPriceScale: { borderColor: '#1e293b', autoScale: true },
    });
    candleSeries = priceChart.addCandlestickSeries({
      upColor: '#10b981', downColor: '#ef4444', borderUpColor: '#10b981', borderDownColor: '#ef4444',
      wickUpColor: '#10b981', wickDownColor: '#ef4444',
    });
    oscChart = LightweightCharts.createChart(oDiv, {
      layout: { background: { color: '#080c14' }, textColor: '#94a3b8' },
      grid: { vertLines: { color: '#111827' }, horzLines: { color: '#111827' } },
      timeScale: { borderColor: '#1e293b', timeVisible: true, visible: false, rightOffset: 14 },
      rightPriceScale: { borderColor: '#1e293b', autoScale: true },
    });
    oscFastSeries = oscChart.addHistogramSeries({ color: '#38bdf8', priceLineVisible: false });
    oscSlowSeries = oscChart.addLineSeries({ color: '#f59e0b', lineWidth: 2, priceLineVisible: false });

    priceChart.timeScale().subscribeVisibleLogicalRangeChange(r => {
      if (r && oscChart) oscChart.timeScale().setVisibleLogicalRange(r);
    });
    oscChart.timeScale().subscribeVisibleLogicalRangeChange(r => {
      if (r && priceChart) priceChart.timeScale().setVisibleLogicalRange(r);
    });
    priceChart.subscribeClick(param => {
      if (!param || !param.time || !currentSymbolData || !currentSymbolData.bars) return;
      const bar = currentSymbolData.bars.find(b => b.time === param.time);
      if (bar) loadSymbol(currentSymbol, bar.origIdx);
    });
    new ResizeObserver(() => {
      if (priceChart) priceChart.applyOptions({ width: pDiv.clientWidth, height: pDiv.clientHeight });
      if (oscChart) oscChart.applyOptions({ width: oDiv.clientWidth, height: oDiv.clientHeight });
    }).observe(pDiv);
  }
}

function getEvalLogicalIndex(bars, dash) {
  if (!Array.isArray(bars) || bars.length === 0) return -1;
  if (currentSymbolData && currentSymbolData.as_of_bar_logical_idx != null && currentSymbolData.as_of_bar_logical_idx >= 0 && currentSymbolData.as_of_bar_logical_idx < bars.length) {
    return currentSymbolData.as_of_bar_logical_idx;
  }
  if (dash && dash.bar_index != null) {
    const found = bars.findIndex(b => b.origIdx === dash.bar_index);
    if (found >= 0) return found;
  }
  return bars.length - 1;
}

let _lbrHasLoadedChart = false;
let _lbrPrevBarCount = 0;
const LBR_MIN_RIGHT_OFFSET = 14;

function fitYAxisToCurrentPrice(bars, fullHistory = false) {
  if (!priceChart || !oscChart) return;
  const nBars = Array.isArray(bars) ? bars.length : 0;
  const evalIdx = getEvalLogicalIndex(bars, currentSymbolData && currentSymbolData.dashboard);
  const isHistFocus = !fullHistory && evalIdx >= 0 && evalIdx < nBars - 1 && (Boolean(currentAsOfDate) || document.getElementById('hdr_inspect_badge').style.display !== 'none');
  let fromIdx = fullHistory ? 0 : (isHistFocus ? Math.max(0, evalIdx - 85) : Math.max(0, nBars - 120));
  let toIdx = isHistFocus ? Math.min(nBars + LBR_MIN_RIGHT_OFFSET, evalIdx + 25) : (Math.max(10, nBars - 1) + LBR_MIN_RIGHT_OFFSET);

  if (!fullHistory && !isHistFocus && _lbrHasLoadedChart && nBars > 0) {
    try {
      const savedLR = priceChart.timeScale().getVisibleLogicalRange();
      if (savedLR) {
        const span = Math.max(15, savedLR.to - savedLR.from);
        const refLast = _lbrPrevBarCount > 0 ? (_lbrPrevBarCount - 1) : (nBars - 1);
        let rightMargin = savedLR.to - refLast;
        if (rightMargin >= -2) rightMargin = Math.max(rightMargin, LBR_MIN_RIGHT_OFFSET);
        toIdx = (nBars - 1) + rightMargin;
        fromIdx = toIdx - span;
      }
    } catch (e) {}
  }
  _lbrHasLoadedChart = true;
  _lbrPrevBarCount = nBars;

  const applyRangeAndAutoScale = (resetToggle) => {
    if (!priceChart || !oscChart) return;
    try {
      if (fullHistory) {
        priceChart.timeScale().setVisibleLogicalRange({ from: 0, to: Math.max(10, nBars - 1) + LBR_MIN_RIGHT_OFFSET });
        oscChart.timeScale().setVisibleLogicalRange({ from: 0, to: Math.max(10, nBars - 1) + LBR_MIN_RIGHT_OFFSET });
      } else if (nBars > 0) {
        priceChart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });
        oscChart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });
      }
    } catch (e) {}

    try {
      if (resetToggle) {
        priceChart.priceScale('right').applyOptions({ autoScale: false });
      }
      priceChart.priceScale('right').applyOptions({
        autoScale: true,
        scaleMargins: { top: 0.08, bottom: 0.10 },
      });
    } catch (e) {}

    try {
      if (resetToggle) {
        oscChart.priceScale('right').applyOptions({ autoScale: false });
      }
      oscChart.priceScale('right').applyOptions({
        autoScale: true,
        scaleMargins: { top: 0.10, bottom: 0.10 },
      });
    } catch (e) {}
  };

  applyRangeAndAutoScale(true);
  requestAnimationFrame(() => applyRangeAndAutoScale(false));
}

function redrawOverlays() {
  if (currentSymbolData) renderCharts(currentSymbolData.bars, currentSymbolData.dashboard, true);
}

function renderCharts(bars, dash, refitZoom = true) {
  ensureCharts();
  overlaySeries.forEach(s => { try { priceChart.removeSeries(s); } catch(e){} });
  overlaySeries = [];

  const evalIdx = getEvalLogicalIndex(bars, dash);
  const evalBar = (evalIdx >= 0 && evalIdx < bars.length) ? bars[evalIdx] : null;

  const candles = bars.map(b => {
    const isImp = b.impulseBullKC || b.impulseBearKC;
    if (isImp) {
      return { time: b.time, open: b.open, high: b.high, low: b.low, close: b.close, color: '#9c27b0', wickColor: '#d8b4fe', borderColor: '#d8b4fe' };
    }
    return { time: b.time, open: b.open, high: b.high, low: b.low, close: b.close };
  });
  candleSeries.setData(candles);

  // Markers for high-conviction Playbooks & Intraday VWAP Reclaims (de-duplicated across consecutive identical pbIDs)
  const chkMarkers = document.getElementById('chk_markers');
  const showSignalMarkers = !chkMarkers || chkMarkers.checked;
  const markers = [];
  bars.forEach((b, idx) => {
    if (b.vwapReclaimLong) markers.push({ time: b.time, position: 'belowBar', color: b.protectedInside ? '#14b8a6' : '#3b82f6', shape: 'arrowUp', text: b.protectedInside ? 'VWAP >YL' : 'VWAP Dip' });
    else if (b.vwapRejectShort) markers.push({ time: b.time, position: 'aboveBar', color: '#ef4444', shape: 'arrowDown', text: 'AM REJ' });
    else if (b.zDayReclaimLong) markers.push({ time: b.time, position: 'belowBar', color: '#f97316', shape: 'arrowUp', text: 'Z-REC' });
    else if (showSignalMarkers && b.convTier === 3 && b.pbID !== 0 && b.pbID !== -10 && (idx === 0 || b.pbID !== bars[idx - 1].pbID)) {
      markers.push({
        time: b.time,
        position: b.pbID < 0 ? 'aboveBar' : 'belowBar',
        color: Math.abs(b.pbID) === 7 ? '#a855f7' : Math.abs(b.pbID) === 3 ? '#f59e0b' : b.pbID > 0 ? '#10b981' : '#ef4444',
        shape: b.pbID < 0 ? 'arrowDown' : 'arrowUp',
        text: `${b.pbID > 0 ? '+'+b.pbID : b.pbID}`,
      });
    }
  });
  if (evalBar && (currentAsOfDate || evalIdx < bars.length - 1) && dash) {
    markers.push({
      time: evalBar.time,
      position: 'aboveBar',
      color: '#38bdf8',
      shape: 'arrowDown',
      text: `📅 ${dash.dateStr}`,
    });
  }
  markers.sort((a, b) => (typeof a.time === 'number' && typeof b.time === 'number' ? a.time - b.time : String(a.time).localeCompare(String(b.time))));
  candleSeries.setMarkers(markers);

  const addLine = (dataArr, color, width = 1, style = 0) => {
    const pts = dataArr.filter(x => x.value !== null && x.value !== undefined);
    if (!pts.length) return;
    const ls = priceChart.addLineSeries({ color, lineWidth: width, lineStyle: style, priceLineVisible: false, lastValueVisible: false });
    ls.setData(pts);
    overlaySeries.push(ls);
  };

  if (document.getElementById('chk_mas').checked) {
    addLine(bars.map(b => ({ time: b.time, value: b.sma5 })), '#3b82f6', 1);
    addLine(bars.map(b => ({ time: b.time, value: b.ema20 })), '#22d3ee', 2);
    addLine(bars.map(b => ({ time: b.time, value: b.sma50 })), '#eab308', 2);
  }
  if (document.getElementById('chk_kc').checked) {
    addLine(bars.map(b => ({ time: b.time, value: b.kcUpper })), 'rgba(148,163,184,0.35)', 1, 2);
    addLine(bars.map(b => ({ time: b.time, value: b.kcLower })), 'rgba(148,163,184,0.35)', 1, 2);
  }
  if (document.getElementById('chk_vwap').checked && currentTf !== '1D') {
    addLine(bars.map(b => ({ time: b.time, value: b.sessVWAP })), '#e879f9', 2);
    addLine(bars.map(b => ({ time: b.time, value: b.dPrevMid })), '#94a3b8', 1, 1);
  }

  if (document.getElementById('chk_3bt').checked && evalBar && evalBar.is3BT) {
    const triBars = bars.slice(Math.max(0, evalIdx - 2), evalIdx + 1);
    if (evalBar.prev2High != null) addLine(triBars.map(b => ({ time: b.time, value: evalBar.prev2High })), '#14b8a6', 1, 2);
    if (evalBar.prev2Low != null) addLine(triBars.map(b => ({ time: b.time, value: evalBar.prev2Low })), '#ef4444', 1, 2);
  }

  // Entry / Stop / T1 / T2 price lines anchored around the evaluated date (extending 10 bars forward to inspect T+1..T+10!)
  if (document.getElementById('chk_targets').checked && dash && dash.entryPrice != null) {
    const anchorIdx = evalIdx >= 0 ? evalIdx : Math.max(0, bars.length - 1);
    const recent = bars.slice(Math.max(0, anchorIdx - 5), Math.min(bars.length, anchorIdx + 11));
    addLine(recent.map(b => ({ time: b.time, value: dash.entryPrice })), '#38bdf8', 1, 2);
    if (dash.stopPrice != null) addLine(recent.map(b => ({ time: b.time, value: dash.stopPrice })), '#ef4444', 1, 2);
    if (dash.target1 != null) addLine(recent.map(b => ({ time: b.time, value: dash.target1 })), '#10b981', 1, 2);
    if (dash.target2 != null) addLine(recent.map(b => ({ time: b.time, value: dash.target2 })), '#34d399', 1, 1);
  }

  // Oscillator Sub-Pane
  oscFastSeries.setData(bars.filter(b => b.oscFast !== null).map(b => ({
    time: b.time, value: b.oscFast, color: b.oscFast >= 0 ? 'rgba(16,185,129,0.7)' : 'rgba(239,68,68,0.7)',
  })));
  oscSlowSeries.setData(bars.filter(b => b.oscSlow !== null).map(b => ({ time: b.time, value: b.oscSlow })));
  if (refitZoom) fitYAxisToCurrentPrice(bars, false);
}

document.addEventListener('keydown', (e) => {
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(tag) || e.metaKey || e.ctrlKey || e.altKey) return;
  const rows = Array.from(document.querySelectorAll('#screener_tbody tr'));
  if (!rows.length) return;
  const curIdx = rows.findIndex(tr => tr.classList.contains('selected-row'));
  let nextIdx = null;
  if (e.key === 'ArrowDown' || e.key === 'j' || e.key === ' ') {
    nextIdx = curIdx < 0 ? 0 : Math.min(curIdx + 1, rows.length - 1);
  } else if (e.key === 'ArrowUp' || e.key === 'k') {
    nextIdx = curIdx < 0 ? 0 : Math.max(curIdx - 1, 0);
  } else if (e.key === 'Home') {
    nextIdx = 0;
  } else if (e.key === 'End') {
    nextIdx = rows.length - 1;
  }
  if (nextIdx !== null) {
    e.preventDefault();
    if (nextIdx !== curIdx || curIdx < 0) {
      rows[nextIdx].scrollIntoView({ block: 'nearest' });
      rows[nextIdx].click();
    }
  }
});

function openParityModal() {
  document.getElementById('parity_modal').style.display = 'flex';
  document.getElementById('parity_body').textContent = 'Running bit-exact Pine Log parity & 4-Invariant audit...';
  fetch('/api/parity_audit').then(r => r.json()).then(d => {
    document.getElementById('parity_body').textContent = JSON.stringify(d, null, 2);
  });
}

function openPlaybookRefModal() {
  document.getElementById('manual_modal').style.display = 'flex';
}

window.addEventListener('DOMContentLoaded', () => {
  runScan();
  loadSymbol(currentSymbol);
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


def main() -> None:
    parser = argparse.ArgumentParser(description="LBR & Shannon Quantitative Screener & Playbook Studio (Port 8791)")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    args = parser.parse_args()
    print(f"Starting LBR & Shannon Quantitative Screener & Playbook Studio on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
