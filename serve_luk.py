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

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, render_template_string, request, send_file

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import build_luk_watchlists
import datastore
import labels
from luk import martin_luk_engine as luk_eng

labels.load()

PORT = int(os.environ.get("PORT", 8792))
WATCHLIST_DIR = ROOT / "data" / "watchlists"
WATCHLIST_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)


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
                "full_symbol": f"NASDAQ:{sym}",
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
    today_str = time.strftime("%Y-%m-%d")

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
        pool[s_clean] = {
            "first_added": today_str,
            "last_seen_date": today_str,
            "last_seen_reason": "USER_MERGED",
            "days_in_pool": 1,
            "days_inactive": 0,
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
    return jsonify({
        "status": "ok",
        "merged": syms,
        "active_count": len(pool),
        "summary": _sanitize_json(summary),
    })


@app.route("/api/universe/discard_staging", methods=["POST"])
def api_universe_discard_staging():
    """Discards staging tickers and records them in user-pruned list."""
    data = request.get_json(force=True, silent=True) or {}
    syms = [s.strip().upper() for s in data.get("symbols", []) if s.strip()]
    staging_file = WATCHLIST_DIR / "luk_staging_new.json"
    user_pruned_file = WATCHLIST_DIR / "luk_user_pruned.json"

    user_pruned = set()
    if user_pruned_file.exists():
        try:
            with open(user_pruned_file, "r") as f:
                user_pruned = set(json.load(f))
        except Exception:
            user_pruned = set()

    for s in syms:
        s_clean = s.split(":")[-1].strip().upper()
        user_pruned.add(s_clean)

    with open(user_pruned_file, "w") as f:
        json.dump(sorted(list(user_pruned)), f, indent=2)

    if staging_file.exists():
        try:
            with open(staging_file, "r") as f:
                staging_rows = json.load(f)
            discard_clean = set(s.split(":")[-1].strip().upper() for s in syms)
            remaining = [r for r in staging_rows if r["symbol"] not in discard_clean]
            with open(staging_file, "w") as f:
                json.dump(remaining, f, indent=2)
        except Exception:
            pass

    return jsonify({"status": "ok", "discarded": syms})


@app.route("/api/reload_dataset", methods=["GET", "POST", "OPTIONS"])
def api_reload_dataset():
    data = get_summary_data()
    return jsonify({"status": "reloaded", "service": "Martin Luk Studio", "port": PORT})


@app.route("/api/refresh", methods=["POST", "GET"])
def api_refresh():
    t0 = time.time()
    limit_str = request.args.get("limit")
    limit = int(limit_str) if limit_str and limit_str.isdigit() else None
    summary = build_luk_watchlists.run_luk_pipeline(max_symbols=limit)
    elapsed = round(time.time() - t0, 2)
    return jsonify({
        "status": "ok",
        "elapsed_s": elapsed,
        "summary": _sanitize_json(summary),
    })


@app.route("/api/watchlist/<category>")
def api_watchlist(category: str):
    cat_clean = category.strip().lower()
    scope = request.args.get("scope", "curated").strip().lower()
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

    symbols = []
    if path.exists():
        with open(path, "r") as f:
            for line in f:
                s = line.strip()
                if s and not s.startswith("#"):
                    symbols.append(s.upper())

    # Enrich symbols with current metrics
    enriched = []
    for s in symbols[:250]:
        ev = build_luk_watchlists.load_and_evaluate_symbol(s)
        if ev:
            enriched.append(ev)

    if cat_clean == "potent":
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
        "rows": _sanitize_json(enriched),
    })


@app.route("/api/bars/<symbol>")
def api_bars(symbol: str):
    sym = symbol.strip().upper()
    if ":" in sym:
        sym = sym.split(":")[-1]
    df = datastore.load_bars(sym)
    if df is None or len(df) < 20:
        return jsonify({"status": "not_found", "symbol": sym}), 404

    ind_df = luk_eng.compute_indicators(df)
    last = ind_df.iloc[-1]
    bucket = luk_eng.classify_bucket(last)
    long_setup = luk_eng.evaluate_consider_long(ind_df)
    short_setup = luk_eng.evaluate_consider_short(ind_df)

    tail_df = ind_df.tail(120)
    bars = []
    for i, (dt_idx, row) in enumerate(tail_df.iterrows()):
        date_str = str(dt_idx)[:10]
        bars.append({
            "date": date_str,
            "open": round(float(row["open"]), 2),
            "high": round(float(row["high"]), 2),
            "low": round(float(row["low"]), 2),
            "close": round(float(row["close"]), 2),
            "volume": int(row["volume"]),
            "ema9": round(float(row["ema9"]), 2) if not math.isnan(row["ema9"]) else None,
            "ema21": round(float(row["ema21"]), 2) if not math.isnan(row["ema21"]) else None,
            "ema50": round(float(row["ema50"]), 2) if not math.isnan(row["ema50"]) else None,
            "ema150": round(float(row["ema150"]), 2) if not math.isnan(row["ema150"]) else None,
            "avwap": None,
        })

    sector = labels.sector(sym) or "Unassigned"
    themes_list = labels.themes(sym) or []
    theme = ", ".join(themes_list[:2]) if themes_list else "Unassigned"

    return jsonify({
        "status": "ok",
        "symbol": sym,
        "sector": sector,
        "theme": theme,
        "bucket": bucket,
        "long_setup": _sanitize_json(long_setup),
        "short_setup": _sanitize_json(short_setup),
        "bars": bars,
    })


@app.route("/api/export/<category>")
def api_export(category: str):
    cat_clean = category.strip().lower()
    scope = request.args.get("scope", "curated").strip().lower()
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
    padding: 8px 14px; background: transparent; border: none; color: var(--muted);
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
  .chart-container { flex: 1; position: relative; padding: 10px; display: flex; flex-direction: column; }
  canvas { width: 100%; height: 100%; flex: 1; }
  .legend {
    display: flex; gap: 12px; font-size: 10px; color: var(--muted); margin-bottom: 6px;
    align-items: center;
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

    <div style="display:flex; gap:8px;">
      <button class="btn btn-purple" onclick="openUniverseModal()">⚙️ Universe &amp; Staging (<span id="stagingBadge">0</span> new)</button>
      <button class="btn btn-accent" onclick="refreshPipeline(this)">⚡ Scan &amp; Refresh</button>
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
      </div>

      <div class="filter-bar">
        <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
          <input type="text" id="filterInput" class="filter-input" placeholder="Search symbol or setup..." onkeyup="filterTable()">
          <select id="scopeSelect" class="filter-input" style="width:165px; font-weight:600; color:var(--accent);" onchange="changeScope()">
            <option value="curated" selected>👑 Luk Curated Pool</option>
            <option value="all">🌐 All Liquid Market</option>
          </select>
          <select id="focusSelect" class="filter-input" style="width:145px;" onchange="filterTable()">
            <option value="all" selected>All Candidates</option>
            <option value="prime">🎯 Top Focus (5-8)</option>
          </select>
          <div style="display:flex; align-items:center; gap:4px; margin-left:4px;">
            <span style="font-size:11px; color:var(--muted); font-weight:600;">Min ATR%:</span>
            <input type="number" id="minAtrInput" class="filter-input" style="width:60px;" placeholder="0.0" step="0.5" min="0" oninput="filterTable()">
          </div>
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
              <th>$ Vol (20D)</th>
              <th>Setup / Alignment</th>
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
        <div class="plan-grid">
          <div class="plan-metric"><div class="plan-lbl">Sector</div><div class="plan-val" style="color:#38bdf8;" id="planSector">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Primary Theme</div><div class="plan-val" style="color:#cbd5e1;" id="planTheme">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Stage / Bucket</div><div class="plan-val" id="planBucketVal">--</div></div>
          <div class="plan-metric"><div class="plan-lbl">Setup Alignment</div><div class="plan-val accent-txt" id="planSetupType">--</div></div>
        </div>
      </div>

      <div class="chart-container">
        <div class="legend">
          <div class="legend-item"><div class="dot" style="background:#38bdf8;"></div> 9 EMA</div>
          <div class="legend-item"><div class="dot" style="background:#f97316;"></div> 21 EMA</div>
          <div class="legend-item"><div class="dot" style="background:#10b981;"></div> 50 EMA</div>
          <div class="legend-item"><div class="dot" style="background:#a855f7;"></div> 150 EMA</div>
          <div class="legend-item"><div class="dot" style="background:#06b6d4;"></div> AVWAP</div>
        </div>
        <canvas id="candleChart"></canvas>
      </div>
    </div>
  </div>
</div>

<script>
let curTab = "consider_long";
let curScope = "curated";
let summaryData = null;
let allRows = [];
let selectedSym = null;
let curBars = [];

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
  tbody.innerHTML = "<tr><td colspan='10' style='text-align:center; padding:20px; color:var(--muted);'>Loading watchlist...</td></tr>";
  try {
    const res = await fetch(`/api/watchlist/${cat}?scope=${curScope}`);
    const d = await res.json();
    allRows = d.rows || [];
    filterTable();
    if (allRows.length > 0) {
      inspectSymbol(allRows[0].symbol);
    }
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan='10' style='text-align:center; color:var(--neg);'>Error loading: ${e}</td></tr>`;
  }
}

function renderTable(rows) {
  const tbody = document.getElementById("tableBody");
  tbody.innerHTML = "";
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
    const sectorTxt = r.sector || "Unassigned";
    const themeTxt = r.theme || "--";

    tr.innerHTML = `
      <td class="sym-col">${r.symbol}</td>
      <td>$${r.close.toFixed(2)}</td>
      <td class="${chgClass}">${chgTxt}</td>
      <td>${r.atr_pct}%</td>
      <td>$${r.dollar_vol_m}M</td>
      <td class="accent-txt">${setupTxt}</td>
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
  const minAtrVal = parseFloat(document.getElementById("minAtrInput")?.value || "0") || 0;
  let rows = allRows;
  if (minAtrVal > 0) {
    rows = rows.filter(r => (parseFloat(r.atr_pct) || 0) >= minAtrVal);
  }
  if (focusMode === "prime") {
    if (curTab === "consider_long" || curTab === "consider_short") {
      rows = rows.filter(r => {
        const s = r.long_setup || r.short_setup;
        return s && s.quality_score >= 80;
      }).slice(0, 8);
    } else if (curTab === "potent" || curTab === "weekly_leaders") {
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
  renderTable(rows);
}

async function inspectSymbol(sym) {
  selectedSym = sym;
  document.getElementById("planSym").textContent = sym;
  try {
    const res = await fetch(`/api/bars/${sym}`);
    const d = await res.json();
    curBars = d.bars || [];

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

    drawChart(curBars);
  } catch (e) {
    console.error("Inspect error:", e);
  }
}

function drawChart(bars) {
  const canvas = document.getElementById("candleChart");
  const ctx = canvas.getContext("2d");
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * window.devicePixelRatio;
  canvas.height = rect.height * window.devicePixelRatio;
  ctx.scale(window.devicePixelRatio, window.devicePixelRatio);

  const w = rect.width;
  const h = rect.height;
  ctx.clearRect(0, 0, w, h);

  if (!bars || bars.length === 0) return;

  const margin = { top: 20, right: 65, bottom: 25, left: 10 };
  const chartW = w - margin.left - margin.right;
  const chartH = h - margin.top - margin.bottom;

  let minP = Infinity, maxP = -Infinity;
  bars.forEach(b => {
    if (b.low < minP) minP = b.low;
    if (b.high > maxP) maxP = b.high;
  });

  const pad = (maxP - minP) * 0.08;
  minP -= pad; maxP += pad;
  const pRange = Math.max(maxP - minP, 1e-4);

  const getY = (p) => margin.top + chartH - ((p - minP) / pRange) * chartH;
  const n = bars.length;
  const step = chartW / n;
  const barW = Math.max(2, step * 0.7);

  // 1. Draw Grid Lines & Y-axis labels
  ctx.font = "10px -apple-system, BlinkMacSystemFont, sans-serif";
  ctx.lineWidth = 1;
  const numPriceTicks = 6;
  for (let i = 0; i <= numPriceTicks; i++) {
    const p = minP + (pRange * (i / numPriceTicks));
    const y = getY(p);
    ctx.strokeStyle = "#172033";
    ctx.setLineDash([2, 4]);
    ctx.beginPath();
    ctx.moveTo(margin.left, y);
    ctx.lineTo(margin.left + chartW, y);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("$" + p.toFixed(2), margin.left + chartW + 8, y);
  }

  // Y-axis border
  ctx.strokeStyle = "#1e293b";
  ctx.beginPath();
  ctx.moveTo(margin.left + chartW, margin.top);
  ctx.lineTo(margin.left + chartW, margin.top + chartH);
  ctx.stroke();

  // X-axis border
  ctx.beginPath();
  ctx.moveTo(margin.left, margin.top + chartH);
  ctx.lineTo(margin.left + chartW, margin.top + chartH);
  ctx.stroke();

  // 2. Draw X-axis Dates & Vertical Grid Lines
  const dateInterval = Math.max(1, Math.floor(n / 7));
  bars.forEach((b, i) => {
    if (i % dateInterval === 0 || i === n - 1) {
      const x = margin.left + i * step + step / 2;
      ctx.strokeStyle = "#131c2e";
      ctx.setLineDash([2, 4]);
      ctx.beginPath();
      ctx.moveTo(x, margin.top);
      ctx.lineTo(x, margin.top + chartH);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#64748b";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      const dtParts = b.date.split("-");
      const dTxt = dtParts.length >= 3 ? `${dtParts[1]}/${dtParts[2]}` : b.date;
      ctx.fillText(dTxt, x, margin.top + chartH + 6);
    }
  });

  // 3. Draw Candlesticks
  bars.forEach((b, i) => {
    const x = margin.left + i * step + step / 2;
    const yOpen = getY(b.open);
    const yClose = getY(b.close);
    const yHigh = getY(b.high);
    const yLow = getY(b.low);
    const isUp = b.close >= b.open;

    ctx.strokeStyle = isUp ? "#10b981" : "#ef4444";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x, yHigh);
    ctx.lineTo(x, yLow);
    ctx.stroke();

    ctx.fillStyle = isUp ? "#10b981" : "#ef4444";
    const top = Math.min(yOpen, yClose);
    const height = Math.max(Math.abs(yClose - yOpen), 1);
    ctx.fillRect(x - barW / 2, top, barW, height);
  });

  // 4. Helper line drawer for EMAs and AVWAP
  function drawLine(key, color, dash = []) {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.setLineDash(dash);
    ctx.beginPath();
    let started = false;
    bars.forEach((b, i) => {
      const val = b[key];
      if (val != null) {
        const x = margin.left + i * step + step / 2;
        const y = getY(val);
        if (!started) { ctx.moveTo(x, y); started = true; }
        else { ctx.lineTo(x, y); }
      }
    });
    ctx.stroke();
    ctx.setLineDash([]);
  }

  drawLine("ema9", "#38bdf8");
  drawLine("ema21", "#f97316");
  drawLine("ema50", "#10b981");
  drawLine("ema150", "#a855f7");
  drawLine("avwap", "#06b6d4");

  // 5. Current Price Badge on right edge
  const lastBar = bars[bars.length - 1];
  if (lastBar) {
    const yLast = getY(lastBar.close);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(margin.left + chartW, yLast - 8, margin.right - 2, 16);
    ctx.fillStyle = "#0f172a";
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = "bold 9px monospace";
    ctx.fillText("$" + lastBar.close.toFixed(2), margin.left + chartW + 3, yLast);
  }
}

function copyCurrentWatchlist() {
  const syms = allRows.map(r => r.full_symbol || r.symbol).join(", ");
  navigator.clipboard.writeText(syms);
  alert(`Copied ${allRows.length} symbols to clipboard in TradingView format (with exchange)!`);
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
  await loadWatchlistData("consider_long");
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
      <th>Scan Origin</th>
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
    tbody.innerHTML = "<tr><td colspan='10' style='text-align:center; padding:20px; color:var(--muted);'>No newly discovered candidates awaiting merge</td></tr>";
    return;
  }
  rows.forEach(r => {
    const tr = document.createElement("tr");
    const scanBadge = r.scan_type === "POTENT" ? "⚡ Potent Mover" : "🏆 Weekly Leader";
    const chg = r.pct_change || 0;
    const chgClass = chg >= 0 ? "pos-txt" : "neg-txt";
    const chgTxt = `${chg > 0 ? "+" : ""}${chg.toFixed(2)}%`;
    tr.innerHTML = `
      <td><input type="checkbox" class="stagingCheck" value="${r.symbol}"></td>
      <td class="sym-col">${r.symbol}</td>
      <td>$${(r.close || 0).toFixed(2)}</td>
      <td class="accent-txt">${scanBadge}</td>
      <td class="${chgClass}">${chgTxt}</td>
      <td>${(r.roc30 || 0).toFixed(1)}%</td>
      <td>${(r.atr_pct || 0).toFixed(2)}%</td>
      <td>$${(r.dollar_vol_m || 0).toFixed(1)}M</td>
      <td style="color:#94a3b8; font-size:10px;">${r.sector || "Unassigned"} <span style="color:#64748b;">(${r.theme || "--"})</span></td>
      <td style="text-align:right; white-space:nowrap;">
        <button class="btn-merge" onclick="mergeSingle('${r.symbol}')">➕ Merge</button>
        <button class="btn-discard" onclick="discardSingle('${r.symbol}')" style="margin-left:4px;">✕ Discard</button>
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
          <button id="modalTabStaging" class="modal-tab-btn" onclick="switchModalTab('staging')">Staging &amp; New Discoveries (<span id="stagingCount">0</span>)</button>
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
