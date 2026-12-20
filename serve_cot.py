#!/usr/bin/env python3
"""serve_cot.py — Local CFTC Commitments of Traders (COT) Dashboard & Situation Interpreter (Port 8795).

Features:
- Free, official CFTC Legacy Futures-Only (6dca-aqww) data cached locally in Parquet.
- Grouped Net Positioning bar chart (Large Specs, Commercials, Small Specs) with 1Y/3Y range envelopes.
- Synchronized Open Interest bar panel with interactive hover crosshair & tooltips.
- Asset-class-aware "What This Points Towards" interpretation engine (Commercials vs. Large Specs,
  3Y COT Index extremes, flow mechanics: fresh buying vs. short covering, VIX inverse-vol handling).
- All-Markets Extremes Radar to spot crowded or washed-out futures across Indices, Metals, Energy,
  Rates, Currencies, Crypto, and Agriculture.

Run: .venv/bin/python serve_cot.py --port 8795
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from flask import Flask, jsonify, render_template_string, request
from flask.json.provider import DefaultJSONProvider

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import breadth_engine as be
import cot_engine as ce

PORT = int(os.environ.get("PORT", 8795))

app = Flask(__name__)


class SafeJSONProvider(DefaultJSONProvider):
    """Sanitizes NaN and Infinity to None (null) for RFC 8259 compliance."""
    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            elif isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            elif isinstance(o, list):
                return [sanitize(v) for v in o]
            elif isinstance(o, (np.floating, np.integer, np.bool_)):
                return o.item()
            return o
        return super().dumps(sanitize(obj), **kwargs)


app.json = SafeJSONProvider(app)


@app.after_request
def add_no_cache_headers(resp):
    if request.path.startswith("/api/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return resp


@app.route("/api/contracts")
def api_contracts():
    return jsonify({"contracts": ce.CONTRACTS})


@app.route("/api/cot")
def api_cot():
    symbol = request.args.get("symbol", "ES").upper().strip()
    try:
        years = int(request.args.get("years", "1"))
    except ValueError:
        years = 1
    years = max(1, min(5, years))
    try:
        payload = ce.get_contract_payload(symbol=symbol, years=years)
        return jsonify(payload)
    except KeyError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": f"Failed to load COT data: {exc}"}), 500


@app.route("/api/radar")
def api_radar():
    try:
        rows = ce.get_market_radar()
        latest_date = rows[0]["report_date"] if rows else None
        return jsonify({"latest_date": latest_date, "count": len(rows), "markets": rows})
    except Exception as exc:
        return jsonify({"error": f"Failed to compute COT radar: {exc}"}), 500


@app.route("/api/breadth")
def api_breadth():
    try:
        return jsonify(be.load_breadth_data(force_recompute=False))
    except Exception as exc:
        return jsonify({"error": f"Failed to load breadth data: {exc}"}), 500


@app.route("/api/breadth/recompute", methods=["POST"])
def api_breadth_recompute():
    try:
        return jsonify(be.load_breadth_data(force_recompute=True))
    except Exception as exc:
        return jsonify({"error": f"Failed to recompute breadth: {exc}"}), 500


@app.route("/api/ticker_chart")
def api_ticker_chart():
    sym = request.args.get("symbol", "").strip().upper()
    if not sym:
        return jsonify({"error": "Missing symbol"}), 400
    focus_date = request.args.get("date", "").strip()
    compare_date = request.args.get("compare_date", "").strip()
    try:
        bars_n = int(request.args.get("bars", "120"))
    except ValueError:
        bars_n = 120
    bars_n = max(30, min(260, bars_n))

    try:
        import datastore
        df = datastore.load_bars(sym)
    except Exception as exc:
        return jsonify({"error": f"Failed loading bars for {sym}: {exc}"}), 500

    if df is None or df.empty:
        return jsonify({"error": f"No bars found for {sym}"}), 404

    sub = df.tail(bars_n + 80).copy()
    close = sub["close"].astype(float)
    sub["ema10"] = close.ewm(span=10, adjust=False).mean()
    sub["ema20"] = close.ewm(span=20, adjust=False).mean()
    sub["sma50"] = close.rolling(50, min_periods=20).mean()
    sub = sub.tail(bars_n)

    company = ""
    try:
        company = be._load_company_names().get(sym, "")
    except Exception:
        pass

    sector = ""
    themes: list[str] = []
    try:
        import labels
        labels.load()
        sector = labels.sector(sym) or ""
        themes = list(labels.themes(sym) or [])
    except Exception:
        pass

    bars_out = []
    for idx, row in sub.iterrows():
        dt_str = str(idx.date()) if hasattr(idx, "date") else str(idx)[:10]
        bars_out.append({
            "date": dt_str,
            "open": round(float(row["open"]), 4),
            "high": round(float(row["high"]), 4),
            "low": round(float(row["low"]), 4),
            "close": round(float(row["close"]), 4),
            "volume": int(round(float(row["volume"]))),
            "ema10": round(float(row["ema10"]), 4) if np.isfinite(row["ema10"]) else None,
            "ema20": round(float(row["ema20"]), 4) if np.isfinite(row["ema20"]) else None,
            "sma50": round(float(row["sma50"]), 4) if np.isfinite(row["sma50"]) else None,
        })

    return jsonify({
        "symbol": sym,
        "company": company,
        "sector": sector,
        "themes": themes,
        "focus_date": focus_date,
        "compare_date": compare_date,
        "bars": bars_out,
    })


@app.route("/api/reload_dataset", methods=["POST", "GET"])
def api_reload_dataset():
    try:
        b = be.load_breadth_data(force_recompute=True)
        return jsonify({
            "ok": True,
            "status": "reloaded",
            "port": PORT,
            "breadth_latest": b.get("latest_date"),
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/api/refresh", methods=["POST"])
@app.route("/api/reload", methods=["POST", "GET"])
def api_refresh():
    try:
        df = ce.load_cot_data(force_refresh=True)
        tff = ce.load_tff_data(force_refresh=True)
        latest_date = str(df["report_date"].max()) if not df.empty else None
        return jsonify({
            "ok": True,
            "status": "reloaded",
            "rows": len(df),
            "tff_rows": len(tff),
            "latest_date": latest_date,
        })
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "ok", "service": "serve_cot", "port": PORT})


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>COT Data &amp; Positioning Interpreter | EPs Studio</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #0b0e14;
  --panel: #11151e;
  --panel-2: #161b26;
  --hover: #1d2433;
  --border: #202838;
  --border-bright: #2e3a52;
  --text: #f1f5f9;
  --muted: #94a3b8;
  --dim: #64748b;
  --amber: #f59e0b;
  --amber-soft: rgba(245, 158, 11, 0.14);
  --blue: #60a5fa;
  --coral: #f87171;
  --gold: #eab308;
  --green: #10b981;
  --green-soft: rgba(16, 185, 129, 0.14);
  --red: #ef4444;
  --red-soft: rgba(239, 68, 68, 0.14);
  --oi-bar: #365242;
  --oi-bar-hi: #4ade80;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  background: var(--bg);
  color: var(--text);
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  font-size: 13px;
}

/* Header */
header {
  height: 52px;
  background: var(--panel);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 18px;
  gap: 14px;
  flex-shrink: 0;
  z-index: 30;
}
.hdr-left { display: flex; align-items: center; gap: 14px; }
.brand {
  display: flex; align-items: center; gap: 8px;
  font-weight: 700; font-size: 14px; letter-spacing: -0.01em;
}
.live-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--amber);
  box-shadow: 0 0 8px var(--amber);
}
.port-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; font-weight: 600;
  padding: 2px 7px; border-radius: 4px;
  background: var(--panel-2); border: 1px solid var(--border);
  color: var(--muted);
}
.date-pill {
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px; color: var(--muted);
}

.view-tabs {
  display: flex; gap: 4px; background: var(--bg);
  padding: 3px; border-radius: 7px; border: 1px solid var(--border);
}
.view-tab {
  background: transparent; border: none; color: var(--muted);
  padding: 5px 12px; border-radius: 5px; cursor: pointer;
  font-size: 12px; font-weight: 600; transition: 0.15s;
}
.view-tab.active { background: var(--panel-2); color: var(--text); }
.view-tab:hover:not(.active) { color: var(--text); }

.hdr-right { display: flex; align-items: center; gap: 10px; }

/* Custom Market Dropdown */
.market-picker { position: relative; }
.market-btn {
  display: flex; align-items: center; justify-content: space-between; gap: 12px;
  min-width: 220px; height: 32px; padding: 0 12px;
  background: var(--panel-2); border: 1px solid var(--border-bright);
  border-radius: 7px; color: var(--text); font-size: 12.5px; font-weight: 600;
  cursor: pointer; transition: border-color 0.15s;
}
.market-btn:hover { border-color: var(--amber); }
.market-menu {
  position: absolute; top: 38px; right: 0; width: 290px;
  max-height: 460px; overflow-y: auto;
  background: #141821; border: 1px solid var(--border-bright);
  border-radius: 10px; box-shadow: 0 18px 42px rgba(0,0,0,0.65);
  display: none; z-index: 100;
}
.market-menu.open { display: block; }
.market-search-wrap {
  position: sticky; top: 0; background: #141821;
  padding: 10px; border-bottom: 1px solid var(--border);
}
.market-search {
  width: 100%; height: 32px; padding: 0 10px;
  background: var(--bg); border: 1px solid var(--border);
  border-radius: 6px; color: var(--text); font-size: 12px; outline: none;
}
.market-search:focus { border-color: var(--amber); }
.market-group-lbl {
  font-size: 10px; font-weight: 700; letter-spacing: 0.08em;
  color: var(--dim); padding: 10px 14px 4px;
}
.market-item {
  display: flex; align-items: center; justify-content: space-between;
  padding: 7px 14px; cursor: pointer; font-size: 12.5px; color: #cbd5e1;
}
.market-item:hover { background: var(--hover); color: var(--text); }
.market-item.active {
  background: rgba(245, 158, 11, 0.15);
  color: #fbbf24; font-weight: 600;
}
.market-item .sym {
  font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--dim);
}
.market-item.active .sym { color: #fbbf24; }

/* Timeframe pills */
.tf-group {
  display: flex; background: var(--bg); border: 1px solid var(--border);
  border-radius: 7px; padding: 2px; gap: 2px;
}
.tf-btn {
  border: none; background: transparent; color: var(--muted);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; font-weight: 600;
  padding: 5px 9px; border-radius: 5px; cursor: pointer;
}
.tf-btn.active { background: var(--amber); color: #0b0e14; }
.tf-btn:hover:not(.active) { color: var(--text); }

.refresh-btn {
  height: 32px; padding: 0 11px; border-radius: 7px;
  background: var(--panel-2); border: 1px solid var(--border);
  color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
}
.refresh-btn:hover { border-color: var(--border-bright); color: var(--text); }
.refresh-btn:disabled { opacity: 0.5; cursor: wait; }

/* Main Layout */
main {
  flex: 1; min-height: 0; display: flex; overflow: hidden; padding: 14px 16px; gap: 14px;
}
.view-pane { width: 100%; height: 100%; min-height: 0; display: none; gap: 14px; }
.view-pane.active { display: flex; }

/* Charts Column */
.charts-col {
  flex: 1 1 66%; min-width: 0;
  display: flex; flex-direction: column; gap: 12px;
}
.card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  display: flex; flex-direction: column;
  overflow: hidden;
}
.chart-main-card { flex: 1 1 70%; min-height: 280px; }
.chart-oi-card { flex: 0 0 28%; min-height: 155px; }

.card-hdr {
  padding: 12px 16px 8px;
  display: flex; align-items: flex-start; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
}
.eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10px; letter-spacing: 0.08em; color: var(--dim);
  text-transform: uppercase;
}
.chart-title {
  font-size: 16px; font-weight: 700; margin-top: 2px;
  display: flex; align-items: baseline; gap: 8px;
}
.chart-sub { font-size: 12.5px; font-weight: 500; color: var(--muted); }

.legend-bar {
  padding: 0 16px 8px;
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; flex-wrap: wrap;
}
.legend-items { display: flex; align-items: center; gap: 16px; flex-wrap: wrap; }
.leg-pill {
  display: flex; align-items: center; gap: 6px;
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  color: #cbd5e1; cursor: pointer; user-select: none;
}
.leg-pill.off { opacity: 0.35; }
.leg-swatch { width: 10px; height: 3px; border-radius: 2px; }
.range-toggles {
  display: flex; align-items: center; gap: 12px;
  font-size: 11.5px; color: var(--muted);
}
.range-toggles label {
  display: flex; align-items: center; gap: 5px; cursor: pointer;
}
.range-toggles input { accent-color: var(--amber); cursor: pointer; }

.canvas-wrap {
  position: relative; flex: 1; min-height: 0; width: 100%;
  padding: 0 10px 8px;
}
canvas { display: block; width: 100%; height: 100%; }

/* Tooltip */
#cotTooltip {
  position: fixed; pointer-events: none; z-index: 200;
  background: rgba(15, 19, 28, 0.96);
  border: 1px solid var(--border-bright);
  border-radius: 8px; padding: 10px 12px;
  box-shadow: 0 12px 28px rgba(0,0,0,0.6);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  min-width: 220px; display: none;
}
.tt-date { font-weight: 700; color: var(--text); margin-bottom: 6px; border-bottom: 1px solid var(--border); padding-bottom: 4px; }
.tt-row { display: flex; justify-content: space-between; gap: 14px; margin: 3px 0; }

/* Interpretation Column */
.interp-col {
  flex: 0 0 385px; max-width: 420px; min-width: 320px;
  min-height: 0; height: 100%;
  display: flex; flex-direction: column; gap: 12px;
  overflow-y: auto; padding-right: 4px; padding-bottom: 16px;
}
.interp-col > .card {
  flex-shrink: 0;
  overflow: visible;
}
.interp-col::-webkit-scrollbar { width: 6px; }
.interp-col::-webkit-scrollbar-thumb { background: var(--border-bright); border-radius: 3px; }

.verdict-card { padding: 15px 16px; }
.verdict-top {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin-bottom: 8px;
}
.bias-badge {
  font-family: 'JetBrains Mono', monospace;
  font-size: 10.5px; font-weight: 700; letter-spacing: 0.05em;
  padding: 3px 8px; border-radius: 5px; text-transform: uppercase;
}
.bias-bullish { background: var(--green-soft); color: #34d399; border: 1px solid rgba(16,185,129,0.35); }
.bias-bearish { background: var(--red-soft); color: #f87171; border: 1px solid rgba(239,68,68,0.35); }
.bias-caution { background: var(--amber-soft); color: #fbbf24; border: 1px solid rgba(245,158,11,0.35); }
.bias-neutral { background: rgba(148,163,184,0.12); color: #cbd5e1; border: 1px solid rgba(148,163,184,0.25); }

.conv-pill {
  font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--muted);
}
.verdict-title {
  font-size: 14.5px; font-weight: 700; line-height: 1.3; margin-bottom: 8px;
}
.verdict-summary {
  font-size: 12.5px; line-height: 1.55; color: #cbd5e1;
}
.watch-box {
  margin-top: 11px; padding: 9px 11px; border-radius: 7px;
  background: var(--panel-2); border-left: 3px solid var(--amber);
  font-size: 12px; line-height: 1.48; color: #e2e8f0;
}
.watch-box strong { color: #fbbf24; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; display: block; margin-bottom: 2px; }

/* Gauges Card */
.gauges-card { padding: 14px 16px; }
.section-lbl {
  font-family: 'JetBrains Mono', monospace; font-size: 10.5px;
  text-transform: uppercase; letter-spacing: 0.07em; color: var(--dim);
  margin-bottom: 10px; font-weight: 700;
}
.gauge-row { margin-bottom: 11px; }
.gauge-row:last-child { margin-bottom: 0; }
.gauge-hdr {
  display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px;
}
.gauge-track {
  position: relative; height: 8px; border-radius: 4px;
  background: linear-gradient(90deg, rgba(239,68,68,0.22) 0%, rgba(239,68,68,0.22) 20%, #1c2433 20%, #1c2433 80%, rgba(16,185,129,0.22) 80%, rgba(16,185,129,0.22) 100%);
  border: 1px solid var(--border);
}
.gauge-fill {
  position: absolute; top: -2px; width: 10px; height: 10px; border-radius: 50%;
  transform: translateX(-50%); box-shadow: 0 0 8px rgba(0,0,0,0.6);
}

/* Drivers Card */
.drivers-card { padding: 14px 16px; }
.driver-item {
  padding: 9px 0; border-bottom: 1px solid var(--border);
}
.driver-item:last-child { border-bottom: none; padding-bottom: 0; }
.driver-item:first-of-type { padding-top: 2px; }
.driver-top {
  display: flex; align-items: center; justify-content: space-between; gap: 8px;
  margin-bottom: 4px;
}
.driver-title { font-weight: 600; font-size: 12.2px; color: var(--text); }
.driver-tag {
  font-family: 'JetBrains Mono', monospace; font-size: 10.5px; font-weight: 600;
  padding: 2px 6px; border-radius: 4px;
}
.driver-detail { font-size: 11.8px; line-height: 1.48; color: var(--muted); }

/* Radar View */
.radar-wrap {
  flex: 1; display: flex; flex-direction: column; gap: 12px; min-width: 0;
}
.radar-toolbar {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
}
.filter-pills { display: flex; gap: 6px; flex-wrap: wrap; }
.f-pill {
  padding: 5px 10px; border-radius: 6px; font-size: 11.5px; font-weight: 600;
  background: var(--panel); border: 1px solid var(--border); color: var(--muted);
  cursor: pointer;
}
.f-pill.active { background: var(--amber); color: #0b0e14; border-color: var(--amber); }

.radar-table-card { flex: 1; overflow: auto; }
table.radar-tbl {
  width: 100%; border-collapse: collapse; font-size: 12.5px;
}
table.radar-tbl th {
  position: sticky; top: 0; background: var(--panel-2);
  text-align: left; padding: 10px 12px; font-size: 11px;
  font-family: 'JetBrains Mono', monospace; color: var(--muted);
  border-bottom: 1px solid var(--border); z-index: 2;
}
table.radar-tbl td {
  padding: 10px 12px; border-bottom: 1px solid var(--border);
  vertical-align: middle;
}
table.radar-tbl tr { cursor: pointer; transition: background 0.12s; }
table.radar-tbl tbody tr:hover { background: var(--hover); }
.mono { font-family: 'JetBrains Mono', monospace; }
.num-pos { color: #34d399; }
.num-neg { color: #f87171; }

/* Market Breadth View */
.breadth-wrap {
  flex: 1; display: flex; flex-direction: column; gap: 10px; min-width: 0; min-height: 0;
}
.breadth-banner {
  padding: 12px 16px; display: flex; flex-direction: column; gap: 10px; flex-shrink: 0;
}
.breadth-banner-top {
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.breadth-evo-grid {
  display: grid; grid-template-columns: repeat(4, minmax(150px, 1fr)); gap: 8px;
}
.evo-pill {
  background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 7px; padding: 7px 10px;
}
.evo-lbl { font-size: 10.5px; color: var(--dim); text-transform: uppercase; letter-spacing: 0.05em; }
.evo-val { font-family: 'JetBrains Mono', monospace; font-size: 13.5px; font-weight: 700; margin-top: 2px; }
.evo-delta { font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: var(--muted); margin-top: 2px; }

.breadth-bars-row {
  display: flex; align-items: center; justify-content: center; gap: 28px; flex-wrap: wrap;
  padding: 6px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; flex-shrink: 0;
  font-family: 'JetBrains Mono', monospace; font-size: 11px;
}
.split-bar-item { display: flex; align-items: center; gap: 8px; }
.split-bar-track {
  width: 130px; height: 7px; border-radius: 4px; overflow: hidden; display: flex; background: #1c2433;
}

.breadth-table-card { flex: 1; min-height: 0; overflow: auto; }
table.breadth-tbl {
  width: 100%; border-collapse: collapse; font-family: 'JetBrains Mono', monospace; font-size: 11.5px;
  text-align: center;
}
table.breadth-tbl thead th {
  position: sticky; top: 0; z-index: 3; padding: 6px 6px; font-size: 10.5px; font-weight: 700;
  border-right: 1px solid rgba(0,0,0,0.25); border-bottom: 1px solid var(--border);
}
table.breadth-tbl thead tr.grp-row th { top: 0; padding: 5px 6px; font-size: 11px; }
table.breadth-tbl thead tr.sub-row th { top: 26px; font-size: 10px; line-height: 1.25; }
.bh-yellow { background: #eab308; color: #0b0e14; }
.bh-green  { background: #22c55e; color: #0b0e14; }
.bh-purple { background: #a855f7; color: #ffffff; }
.bh-blue   { background: #3b82f6; color: #ffffff; }

table.breadth-tbl td {
  padding: 6px 6px; border-bottom: 1px solid rgba(32, 40, 56, 0.75);
  border-right: 1px solid rgba(32, 40, 56, 0.35); white-space: nowrap;
}
table.breadth-tbl tbody tr:hover td { filter: brightness(1.16); }
.c-g3 { background: rgba(22, 163, 74, 0.85); color: #ffffff; font-weight: 700; }
.c-g2 { background: rgba(21, 128, 61, 0.55); color: #dcfce7; font-weight: 600; }
.c-g1 { background: rgba(21, 128, 61, 0.28); color: #bbf7d0; }
.c-r3 { background: rgba(220, 38, 38, 0.85); color: #ffffff; font-weight: 700; }
.c-r2 { background: rgba(185, 28, 28, 0.55); color: #fee2e2; font-weight: 600; }
.c-r1 { background: rgba(153, 27, 27, 0.30); color: #fecaca; }

.breadth-sub-toolbar {
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  flex-shrink: 0;
}
.breadth-subpane { display: none; flex: 1; min-height: 0; flex-direction: column; gap: 10px; }
.breadth-subpane.active { display: flex; }

/* 20%-in-5D Breadth Sub-view */
.m20-card { padding: 14px 16px 10px; flex-shrink: 0; }
.m20-hdr {
  display: flex; align-items: flex-start; justify-content: space-between; gap: 12px;
  margin-bottom: 10px;
}
.m20-title { font-size: 15px; font-weight: 700; color: var(--text); }
.m20-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; }
.m20-status-strip {
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  padding: 6px 10px; border-radius: 7px; background: var(--panel-2); border: 1px solid var(--border);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; margin-bottom: 8px;
}
.m20-status-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.m20-eod-pill {
  padding: 2px 7px; border-radius: 4px; background: rgba(245, 158, 11, 0.14);
  color: #fbbf24; border: 1px solid rgba(245, 158, 11, 0.3); font-size: 10.5px; font-weight: 600;
}
.m20-up-pill {
  padding: 2px 8px; border-radius: 4px; background: rgba(34, 197, 94, 0.15);
  color: #4ade80; border: 1px solid rgba(34, 197, 94, 0.32); font-weight: 600;
}
.m20-dn-pill {
  padding: 2px 8px; border-radius: 4px; background: rgba(239, 68, 68, 0.15);
  color: #f87171; border: 1px solid rgba(239, 68, 68, 0.32); font-weight: 600;
}
.m20-canvas-wrap { position: relative; width: 100%; height: 265px; }
.m20-session-bar {
  display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
  padding-top: 8px; border-top: 1px solid var(--border); margin-top: 6px;
}
.m20-select {
  height: 30px; padding: 0 10px; border-radius: 6px;
  background: var(--panel-2); border: 1px solid var(--border-bright); color: var(--text);
  font-family: 'JetBrains Mono', monospace; font-size: 11.5px; outline: none; cursor: pointer;
}
.m20-select:focus { border-color: var(--amber); }

.m20-table-card { flex: 1; min-height: 180px; overflow: auto; }
table.m20-tbl { width: 100%; border-collapse: collapse; font-size: 12.5px; }
table.m20-tbl thead th {
  position: sticky; top: 0; z-index: 2; background: var(--panel-2);
  padding: 9px 12px; font-size: 11px; font-weight: 600; color: var(--muted);
  border-bottom: 1px solid var(--border); text-align: left; cursor: pointer; user-select: none;
}
table.m20-tbl thead th.num { text-align: right; }
table.m20-tbl thead th:hover { color: var(--text); }
table.m20-tbl tbody tr { cursor: pointer; transition: background 0.12s; }
table.m20-tbl tbody tr:hover { background: var(--hover); }
table.m20-tbl td { padding: 8px 12px; border-bottom: 1px solid rgba(32, 40, 56, 0.7); white-space: nowrap; }
table.m20-tbl td.sym { font-family: 'JetBrains Mono', monospace; font-weight: 700; color: #eab308; }
table.m20-tbl td.comp { color: #cbd5e1; max-width: 340px; overflow: hidden; text-overflow: ellipsis; }
table.m20-tbl td.num { text-align: right; font-family: 'JetBrains Mono', monospace; }

/* Inline Ticker Chart Modal */
.m20-modal-backdrop {
  position: fixed; inset: 0; z-index: 300; background: rgba(4, 6, 12, 0.78);
  backdrop-filter: blur(4px); display: none; align-items: center; justify-content: center;
}
.m20-modal-backdrop.open { display: flex; }
.m20-modal-card {
  width: min(940px, 94vw); height: min(620px, 84vh);
  background: var(--panel); border: 1px solid var(--border-bright); border-radius: 12px;
  box-shadow: 0 24px 64px rgba(0, 0, 0, 0.75);
  display: flex; flex-direction: column; overflow: hidden;
}
.m20-modal-hdr {
  padding: 12px 16px; border-bottom: 1px solid var(--border); background: var(--panel-2);
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
.m20-modal-meta {
  padding: 7px 16px; border-bottom: 1px solid var(--border);
  display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--muted);
}
.m20-modal-canvas-wrap { flex: 1; min-height: 0; padding: 10px 14px; position: relative; }

@media (max-width: 1050px) {
  body { height: auto; overflow: auto; }
  .view-pane.active { flex-direction: column; }
  .interp-col { flex: none; max-width: none; width: 100%; }
  .chart-main-card { min-height: 340px; }
  .chart-oi-card { min-height: 170px; }
}
</style>
</head>
<body>
<header>
  <div class="hdr-left">
    <div class="brand">
      <span class="live-dot"></span>
      <span>COT Data</span>
      <span class="port-pill">CFTC · PORT 8795</span>
    </div>
    <div class="view-tabs">
      <button class="view-tab active" data-view="chart">Chart &amp; Situation</button>
      <button class="view-tab" data-view="radar">Extremes Radar</button>
      <button class="view-tab" data-view="breadth">Market Breadth</button>
    </div>
    <span class="date-pill" id="latestDatePill">Loading CFTC data…</span>
  </div>

  <div class="hdr-right">
    <div class="market-picker" id="marketPicker">
      <button class="market-btn" id="marketBtn">
        <span id="marketBtnLabel">S&amp;P 500 E-Mini (ES)</span>
        <span style="color:var(--muted)">▾</span>
      </button>
      <div class="market-menu" id="marketMenu">
        <div class="market-search-wrap">
          <input class="market-search" id="marketSearch" placeholder="Search markets..." autocomplete="off"/>
        </div>
        <div id="marketList"></div>
      </div>
    </div>

    <div class="tf-group" id="tfGroup">
      <button class="tf-btn active" data-years="1">1Y</button>
      <button class="tf-btn" data-years="2">2Y</button>
      <button class="tf-btn" data-years="3">3Y</button>
      <button class="tf-btn" data-years="5">5Y</button>
    </div>

    <button class="refresh-btn" id="refreshBtn" title="Fetch latest weekly data from CFTC SODA API">↻ Refresh</button>
  </div>
</header>

<main>
  <!-- VIEW 1: Chart & Situation Interpreter -->
  <section class="view-pane active" id="viewChart">
    <div class="charts-col">
      <div class="card chart-main-card">
        <div class="card-hdr">
          <div>
            <div class="eyebrow" id="chartEyebrow">CFTC · COMMITMENT OF TRADERS (LEGACY FUTURES)</div>
            <div class="chart-title">
              <span id="chartTitleName">S&amp;P 500 E-Mini — ES</span>
              <span class="chart-sub" id="chartSubTitle">· Net Positioning</span>
            </div>
          </div>
          <div class="range-toggles">
            <div class="tf-group" id="reportModeGroup" style="display:none;margin-right:4px;">
              <button class="tf-btn active" data-mode="legacy" style="font-family:Inter,sans-serif;font-size:11px;">Legacy</button>
              <button class="tf-btn" data-mode="tff" style="font-family:Inter,sans-serif;font-size:11px;" title="Asset Managers (Real Money / NAAIM proxy) vs. Leveraged Hedge Funds">Institutional (TFF)</button>
            </div>
            <span class="mono" id="weeksBadge" style="color:var(--dim)">52 weeks</span>
            <label><input type="checkbox" id="chk3yRange" checked/> 3yr range</label>
            <label><input type="checkbox" id="chk1yRange" checked/> 1yr range</label>
          </div>
        </div>
        <div class="legend-bar">
          <div class="legend-items" id="legendLegacy">
            <div class="leg-pill" data-series="large">
              <span class="leg-swatch" style="background:var(--blue)"></span>
              <span>Large Specs</span>
              <span id="legLargeVal" style="color:var(--blue)">—</span>
            </div>
            <div class="leg-pill" data-series="comm">
              <span class="leg-swatch" style="background:var(--coral)"></span>
              <span>Commercials</span>
              <span id="legCommVal" style="color:var(--coral)">—</span>
            </div>
            <div class="leg-pill" data-series="small">
              <span class="leg-swatch" style="background:var(--gold)"></span>
              <span>Small Specs</span>
              <span id="legSmallVal" style="color:var(--gold)">—</span>
            </div>
          </div>
          <div class="legend-items" id="legendTff" style="display:none;">
            <div class="leg-pill" data-series="asset_mgr">
              <span class="leg-swatch" style="background:#10b981"></span>
              <span>Asset Managers (Real Money)</span>
              <span id="legAmVal" style="color:#10b981">—</span>
            </div>
            <div class="leg-pill" data-series="lev_money">
              <span class="leg-swatch" style="background:#a855f7"></span>
              <span>Hedge Funds (Leveraged)</span>
              <span id="legLmVal" style="color:#a855f7">—</span>
            </div>
            <div class="leg-pill" data-series="dealer">
              <span class="leg-swatch" style="background:#60a5fa"></span>
              <span>Dealers</span>
              <span id="legDlVal" style="color:#60a5fa">—</span>
            </div>
          </div>
        </div>
        <div class="canvas-wrap">
          <canvas id="netCanvas"></canvas>
        </div>
      </div>

      <div class="card chart-oi-card">
        <div class="card-hdr" style="padding-bottom:4px;">
          <div class="eyebrow">OPEN INTEREST</div>
          <div class="eyebrow" id="oiLatestLbl">Total contracts outstanding</div>
        </div>
        <div class="canvas-wrap">
          <canvas id="oiCanvas"></canvas>
        </div>
      </div>
    </div>

    <aside class="interp-col">
      <div class="card verdict-card" id="combinedCard" style="display:none;background:linear-gradient(180deg, rgba(245,158,11,0.08) 0%, var(--panel) 100%);border-color:rgba(245,158,11,0.38);">
        <div class="verdict-top" style="margin-bottom:6px;">
          <span class="section-lbl" style="margin:0;color:#fbbf24;">★ Combined Verdict (Legacy + TFF)</span>
          <span class="bias-badge bias-neutral" id="combinedBadge">—</span>
        </div>
        <div class="verdict-title" id="combinedTitle" style="font-size:13.8px;margin-bottom:6px;">—</div>
        <div class="verdict-summary" id="combinedSummary" style="font-size:12.2px;"></div>
      </div>

      <div class="card verdict-card">
        <div class="section-lbl" style="margin-bottom:8px;">Legacy COT Situation</div>
        <div class="verdict-top">
          <span class="bias-badge bias-neutral" id="biasBadge">LOADING</span>
          <span class="conv-pill" id="convPill">Conviction: —</span>
        </div>
        <div class="verdict-title" id="verdictTitle">Analyzing CFTC positioning…</div>
        <div class="verdict-summary" id="verdictSummary"></div>
        <div class="watch-box" id="watchBox" style="display:none;">
          <strong>What to Watch / Confirmation</strong>
          <span id="watchText"></span>
        </div>
      </div>

      <div class="card verdict-card" id="tffCard" style="display:none;border-color:rgba(16,185,129,0.28);">
        <div class="verdict-top" style="margin-bottom:6px;">
          <span class="section-lbl" style="margin:0;">Real Money vs. Hedge Funds (TFF)</span>
          <span class="bias-badge bias-neutral" id="tffToneBadge">—</span>
        </div>
        <div class="verdict-title" id="tffHeadline" style="font-size:13.2px;margin-bottom:6px;">—</div>
        <div class="verdict-summary" id="tffPlain" style="font-size:12px;margin-bottom:10px;"></div>
        <div class="gauge-row" style="margin-bottom:8px;">
          <div class="gauge-hdr" style="font-size:11.5px;">
            <span>Asset Managers (Real Money / NAAIM Proxy)</span>
            <span class="mono" id="gAmVal" style="color:#10b981">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gAmDot" style="left:50%;background:#10b981"></div></div>
        </div>
        <div class="gauge-row">
          <div class="gauge-hdr" style="font-size:11.5px;">
            <span>Leveraged Funds (Hedge Funds / CTAs)</span>
            <span class="mono" id="gLmVal" style="color:#a855f7">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gLmDot" style="left:50%;background:#a855f7"></div></div>
        </div>
      </div>

      <div class="card gauges-card">
        <div class="section-lbl">3-Year COT Index (0% = 3Y Low · 100% = 3Y High)</div>
        <div class="gauge-row">
          <div class="gauge-hdr">
            <span>Commercials (Smart Money / Hedgers)</span>
            <span class="mono" id="gCommVal">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gCommDot" style="left:50%;background:var(--coral)"></div></div>
        </div>
        <div class="gauge-row">
          <div class="gauge-hdr">
            <span>Large Specs (Funds / CTAs)</span>
            <span class="mono" id="gLargeVal">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gLargeDot" style="left:50%;background:var(--blue)"></div></div>
        </div>
        <div class="gauge-row">
          <div class="gauge-hdr">
            <span>Small Specs (Retail)</span>
            <span class="mono" id="gSmallVal">—</span>
          </div>
          <div class="gauge-track"><div class="gauge-fill" id="gSmallDot" style="left:50%;background:var(--gold)"></div></div>
        </div>
      </div>

      <div class="card drivers-card">
        <div class="section-lbl">Positioning Drivers &amp; Flow Mechanics</div>
        <div id="driversList"></div>
      </div>
    </aside>
  </section>

  <!-- VIEW 2: All-Markets Extremes Radar -->
  <section class="view-pane" id="viewRadar">
    <div class="radar-wrap">
      <div class="radar-toolbar">
        <div class="filter-pills" id="radarGroupFilters">
          <button class="f-pill active" data-group="ALL">All Markets</button>
          <button class="f-pill" data-group="INDICES">Indices</button>
          <button class="f-pill" data-group="METALS">Metals</button>
          <button class="f-pill" data-group="ENERGY">Energy</button>
          <button class="f-pill" data-group="RATES">Rates</button>
          <button class="f-pill" data-group="CURRENCIES">Currencies</button>
          <button class="f-pill" data-group="CRYPTO">Crypto</button>
          <button class="f-pill" data-group="AGRICULTURE">Agriculture</button>
        </div>
        <div class="filter-pills" id="radarBiasFilters">
          <button class="f-pill active" data-bias="ALL">Any Bias</button>
          <button class="f-pill" data-bias="bullish">Bullish</button>
          <button class="f-pill" data-bias="bearish">Bearish</button>
          <button class="f-pill" data-bias="caution">Caution</button>
        </div>
      </div>

      <div class="card radar-table-card">
        <table class="radar-tbl">
          <thead>
            <tr>
              <th>Market</th>
              <th>Group</th>
              <th>What It Points Towards</th>
              <th>Conv.</th>
              <th>Large 3Y%</th>
              <th>Comm 3Y%</th>
              <th>Large Net</th>
              <th>4W Spec Flow</th>
            </tr>
          </thead>
          <tbody id="radarBody">
            <tr><td colspan="8" style="text-align:center;color:var(--muted);padding:32px;">Loading all CFTC markets…</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- VIEW 3: Stockbee Market Monitor Breadth -->
  <section class="view-pane" id="viewBreadth">
    <div class="breadth-wrap">
      <div class="breadth-sub-toolbar">
        <div class="view-tabs" id="breadthSubTabs">
          <button class="view-tab active" data-bsub="table">Table</button>
          <button class="view-tab" data-bsub="movers20">20% (5D)</button>
        </div>
        <div class="breadth-bars-row" id="breadthBarsRow" style="display:none;flex:1;justify-content:center;">
          <div class="split-bar-item">
            <span style="color:#4ade80" id="advLbl">Advancing —</span>
            <div class="split-bar-track">
              <div id="advBar" style="background:#22c55e;width:50%;"></div>
              <div id="decBar" style="background:#ef4444;width:50%;"></div>
            </div>
            <span style="color:#f87171" id="decLbl">Declining —</span>
          </div>
          <div class="split-bar-item">
            <span style="color:#60a5fa" id="nhLbl">52W High —</span>
            <div class="split-bar-track">
              <div id="nhBar" style="background:#3b82f6;width:50%;"></div>
              <div id="nlBar" style="background:#f59e0b;width:50%;"></div>
            </div>
            <span style="color:#fbbf24" id="nlLbl">52W Low —</span>
          </div>
        </div>
        <button class="refresh-btn" id="recomputeBreadthBtn" title="Recompute breadth from local bars">↻ Recompute Breadth</button>
      </div>

      <div class="breadth-subpane active" id="breadthTablePane">
        <div class="card breadth-banner">
          <div class="breadth-banner-top">
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <span class="section-lbl" style="margin:0;color:#fbbf24;">★ Evolving Breadth State</span>
              <span class="bias-badge bias-neutral" id="breadthBiasBadge">LOADING</span>
              <strong id="breadthRegimeTitle" style="font-size:14px;">Analyzing US market breadth…</strong>
              <span class="mono" id="breadthDatePill" style="font-size:11px;color:var(--muted);"></span>
            </div>
          </div>
          <div id="breadthSummaryText" style="font-size:12.4px;line-height:1.5;color:#cbd5e1;"></div>
          <div class="breadth-evo-grid" id="breadthEvoGrid"></div>
        </div>

        <div class="card breadth-table-card">
          <table class="breadth-tbl">
            <thead>
              <tr class="grp-row">
                <th class="bh-yellow" rowspan="2">Date</th>
                <th class="bh-yellow" colspan="4">Primary Breadth Indicators</th>
                <th class="bh-green" colspan="8">Secondary Breadth Indicators</th>
                <th class="bh-purple" rowspan="2">10x ATR<br/>Ext.</th>
                <th class="bh-blue" rowspan="2">&gt;50dma</th>
                <th class="bh-yellow" rowspan="2">Stock<br/>Universe</th>
                <th class="bh-yellow" rowspan="2" id="breadthBenchHdr">SPY</th>
              </tr>
              <tr class="sub-row">
                <th class="bh-yellow">Up 4%+<br/>Today</th>
                <th class="bh-yellow">Down 4%+<br/>Today</th>
                <th class="bh-yellow">5 Day<br/>Ratio</th>
                <th class="bh-yellow">10 Day<br/>Ratio</th>
                <th class="bh-green">Up 25%+<br/>Quarter</th>
                <th class="bh-green">Down 25%+<br/>Quarter</th>
                <th class="bh-green">Up 25%+<br/>Month</th>
                <th class="bh-green">Down 25%+<br/>Month</th>
                <th class="bh-green">Up 50%+<br/>Month</th>
                <th class="bh-green">Down 50%+<br/>Month</th>
                <th class="bh-green">Up 13%+<br/>34 Days</th>
                <th class="bh-green">Down 13%+<br/>34 Days</th>
              </tr>
            </thead>
            <tbody id="breadthBody">
              <tr><td colspan="17" style="padding:32px;color:var(--muted);">Loading Stockbee Market Monitor breadth…</td></tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- SUB-VIEW 2: Stocks up or down 20% or more in 5 trading days -->
      <div class="breadth-subpane" id="breadth20Pane">
        <div class="card m20-card">
          <div class="m20-hdr">
            <div>
              <div class="m20-title">Stocks up or down 20% or more in 5 trading days</div>
              <div class="m20-sub">Price ≥ $5 · At least 100,000 shares on each of the 3 prior sessions, excluding the selected day.</div>
            </div>
            <button class="refresh-btn" id="m20RefreshBtn" title="Recompute 20%-in-5D breadth">↻</button>
          </div>

          <div class="m20-status-strip">
            <div class="m20-status-left">
              <strong id="m20StatusDate" style="color:var(--text);">—</strong>
              <span class="m20-eod-pill">EOD</span>
              <span class="m20-up-pill" id="m20UpPill">Up ≥20% · —</span>
              <span class="m20-dn-pill" id="m20DnPill">Down ≥20% · —</span>
              <span id="m20SpyLbl" style="color:#38bdf8;font-weight:600;">SPY —</span>
            </div>
            <span id="m20TrackedLbl" style="color:var(--muted);">— currently tracked stocks</span>
          </div>

          <div class="m20-canvas-wrap">
            <canvas id="movers20Canvas"></canvas>
          </div>

          <div class="m20-session-bar">
            <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
              <span style="font-size:12px;color:var(--muted);font-weight:600;">Session</span>
              <select class="m20-select" id="m20SessionSelect"></select>
              <div class="filter-pills" id="m20DirFilters">
                <button class="f-pill active" data-dir="up" id="m20BtnUp">Up ≥20% (0)</button>
                <button class="f-pill" data-dir="down" id="m20BtnDn">Down ≥20% (0)</button>
                <button class="f-pill" data-dir="both" id="m20BtnBoth">Both (0)</button>
              </div>
            </div>
            <span id="m20CompareLbl" style="font-size:11.5px;color:var(--muted);">Compared with — · Select a ticker for its chart</span>
          </div>
        </div>

        <div class="card m20-table-card">
          <table class="m20-tbl" id="m20Table">
            <thead>
              <tr>
                <th data-sort="symbol">Ticker</th>
                <th data-sort="company">Company</th>
                <th class="num" data-sort="price">Price</th>
                <th class="num" data-sort="price_5d_ago">5D ago</th>
                <th class="num" data-sort="gain_5d_pct">5D gain ↓</th>
                <th class="num" data-sort="prior_3d_min_vol">Prior 3D min vol</th>
              </tr>
            </thead>
            <tbody id="m20TableBody">
              <tr><td colspan="6" style="padding:28px;text-align:center;color:var(--muted);">Loading 20%-in-5D movers…</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  </section>
</main>

<!-- Inline Ticker Chart Modal -->
<div class="m20-modal-backdrop" id="m20ChartModal">
  <div class="m20-modal-card" onclick="event.stopPropagation()">
    <div class="m20-modal-hdr">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
        <span class="mono" id="m20ModalSym" style="font-size:16px;font-weight:700;color:#eab308;">—</span>
        <span id="m20ModalComp" style="font-size:13.5px;font-weight:600;color:var(--text);"></span>
        <span class="bias-badge bias-neutral" id="m20ModalMovePill">—</span>
        <span id="m20ModalTags" style="font-size:11px;color:var(--muted);"></span>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <a id="m20ModalLink8789" href="#" target="_blank" class="refresh-btn" style="text-decoration:none;display:inline-flex;align-items:center;">8789 Chart ↗</a>
        <a id="m20ModalLinkTv" href="#" target="_blank" class="refresh-btn" style="text-decoration:none;display:inline-flex;align-items:center;">TradingView ↗</a>
        <button class="refresh-btn" id="m20ModalCloseBtn">✕ Close</button>
      </div>
    </div>
    <div class="m20-modal-meta">
      <span id="m20ModalHoverInfo">Hover bars for OHLCV &amp; moving averages (10 EMA cyan · 20 EMA amber · 50 SMA pink)</span>
      <span id="m20ModalWindowInfo"></span>
    </div>
    <div class="m20-modal-canvas-wrap">
      <canvas id="m20TickerCanvas"></canvas>
    </div>
  </div>
</div>

<div id="cotTooltip"></div>

<script>
const state = {
  contracts: [],
  symbol: 'ES',
  years: 1,
  reportMode: 'legacy',
  payload: null,
  radar: [],
  radarGroup: 'ALL',
  radarBias: 'ALL',
  show: { large: true, comm: true, small: true, asset_mgr: true, lev_money: true, dealer: true, r3y: true, r1y: true },
  hoverIdx: -1,
  breadthSubView: 'table',
  m20SessionDate: null,
  m20HoverIdx: -1,
  m20Filter: 'up',
  m20SortKey: 'gain_5d_pct',
  m20SortAsc: false,
  m20ChartData: null,
  m20ChartHoverIdx: -1,
};

function fmtSigned(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  const r = Math.round(n);
  if (r < 0) return `(${Math.abs(r).toLocaleString()})`;
  return r.toLocaleString();
}
function fmtPlus(n) {
  if (n === null || n === undefined || Number.isNaN(n)) return '—';
  const r = Math.round(n);
  return (r > 0 ? '+' : '') + r.toLocaleString();
}
function fmtCompact(n) {
  const a = Math.abs(n);
  if (a >= 1e6) return (n / 1e6).toFixed(2) + 'M';
  if (a >= 1e3) return Math.round(n / 1e3) + 'K';
  return String(Math.round(n));
}

async function init() {
  const res = await fetch('/api/contracts');
  const data = await res.json();
  state.contracts = data.contracts || [];
  renderMarketList('');
  await loadContract(state.symbol, state.years);
  loadRadar();
}

function renderMarketList(filter) {
  const q = (filter || '').trim().toLowerCase();
  const listEl = document.getElementById('marketList');
  const groups = {};
  for (const c of state.contracts) {
    const hay = `${c.name} ${c.symbol} ${c.group}`.toLowerCase();
    if (q && !hay.includes(q)) continue;
    if (!groups[c.group]) groups[c.group] = [];
    groups[c.group].push(c);
  }
  let html = '';
  for (const [grp, items] of Object.entries(groups)) {
    html += `<div class="market-group-lbl">${grp}</div>`;
    for (const c of items) {
      const act = c.symbol === state.symbol ? ' active' : '';
      html += `<div class="market-item${act}" data-sym="${c.symbol}">
        <span>${c.name}</span>
        <span class="sym">${c.symbol}</span>
      </div>`;
    }
  }
  listEl.innerHTML = html || `<div style="padding:14px;color:var(--dim);text-align:center;">No matching markets</div>`;
  listEl.querySelectorAll('.market-item').forEach(el => {
    el.addEventListener('click', () => {
      const sym = el.dataset.sym;
      closeMarketMenu();
      selectMarket(sym);
    });
  });
}

function selectMarket(sym) {
  state.symbol = sym;
  const c = state.contracts.find(x => x.symbol === sym);
  if (c) document.getElementById('marketBtnLabel').textContent = `${c.name} (${c.symbol})`;
  renderMarketList(document.getElementById('marketSearch').value);
  loadContract(state.symbol, state.years);
}

let _loadController = null;
let _loadSeq = 0;

async function loadContract(symbol, years) {
  const seq = ++_loadSeq;
  if (_loadController) {
    try { _loadController.abort(); } catch (_) {}
  }
  _loadController = new AbortController();
  document.getElementById('verdictTitle').textContent = `Loading ${symbol}…`;
  try {
    const res = await fetch(
      `/api/cot?symbol=${encodeURIComponent(symbol)}&years=${years}&_t=${Date.now()}`,
      { cache: 'no-store', signal: _loadController.signal }
    );
    const data = await res.json();
    if (seq !== _loadSeq) return; // Ignore stale out-of-order response
    if (data.error) throw new Error(data.error);
    state.payload = data;
    state.hoverIdx = -1;
    renderHeaderMeta(data);
    renderInterpretation(data.analysis);
    drawAllCharts();
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (seq !== _loadSeq) return;
    document.getElementById('verdictTitle').textContent = 'Error loading COT data';
    document.getElementById('verdictSummary').textContent = String(err.message || err);
  }
}

async function loadRadar() {
  try {
    const res = await fetch('/api/radar');
    const data = await res.json();
    state.radar = data.markets || [];
    renderRadar();
  } catch (err) {
    document.getElementById('radarBody').innerHTML = `<tr><td colspan="8" style="color:var(--red);padding:20px;">${err}</td></tr>`;
  }
}

function syncReportModeUI() {
  const hasTff = Boolean(state.payload && state.payload.has_tff && state.payload.tff_series && state.payload.tff_series.length);
  if (!hasTff && state.reportMode === 'tff') state.reportMode = 'legacy';
  const grp = document.getElementById('reportModeGroup');
  grp.style.display = hasTff ? 'flex' : 'none';
  grp.querySelectorAll('.tf-btn').forEach(b => b.classList.toggle('active', b.dataset.mode === state.reportMode));
  const isTff = state.reportMode === 'tff' && hasTff;
  document.getElementById('legendLegacy').style.display = isTff ? 'none' : 'flex';
  document.getElementById('legendTff').style.display = isTff ? 'flex' : 'none';
  document.getElementById('chartEyebrow').textContent = isTff
    ? 'CFTC · TRADERS IN FINANCIAL FUTURES (TFF · INSTITUTIONAL)'
    : 'CFTC · COMMITMENT OF TRADERS (LEGACY FUTURES)';
  document.getElementById('chartSubTitle').textContent = isTff
    ? '· Real Money vs. Hedge Funds'
    : '· Net Positioning';
}

function renderHeaderMeta(data) {
  const c = data.contract;
  document.getElementById('marketBtnLabel').textContent = `${c.name} (${c.symbol})`;
  document.getElementById('chartTitleName').textContent = `${c.name} — ${c.symbol}`;
  document.getElementById('weeksBadge').textContent = `${data.weeks} weeks`;
  if (data.latest_date) {
    document.getElementById('latestDatePill').textContent = `CFTC Report: ${data.latest_date}`;
  }
  const m = data.analysis.metrics || {};
  document.getElementById('legLargeVal').textContent = fmtSigned(m.large_net);
  document.getElementById('legCommVal').textContent = fmtSigned(m.comm_net);
  document.getElementById('legSmallVal').textContent = fmtSigned(m.small_net);
  document.getElementById('oiLatestLbl').textContent = `Total OI: ${(m.open_interest || 0).toLocaleString()} contracts`;

  const inst = data.analysis.institutional;
  if (inst && inst.metrics) {
    document.getElementById('legAmVal').textContent = fmtSigned(inst.metrics.asset_mgr_net);
    document.getElementById('legLmVal').textContent = fmtSigned(inst.metrics.lev_money_net);
    document.getElementById('legDlVal').textContent = fmtSigned(inst.metrics.dealer_net);
  }
  syncReportModeUI();
}

function renderInterpretation(a) {
  const badge = document.getElementById('biasBadge');
  badge.className = `bias-badge bias-${a.bias || 'neutral'}`;
  badge.textContent = (a.bias || 'neutral').toUpperCase();
  document.getElementById('convPill').textContent = `Conviction: ${a.conviction || 0}/100`;
  document.getElementById('verdictTitle').textContent = a.verdict || '';
  document.getElementById('verdictSummary').textContent = a.summary || '';

  const watchBox = document.getElementById('watchBox');
  if (a.watch_for) {
    watchBox.style.display = 'block';
    document.getElementById('watchText').textContent = a.watch_for;
  } else {
    watchBox.style.display = 'none';
  }

  const m = a.metrics || {};
  const setGauge = (valId, dotId, pct) => {
    const p = Math.max(0, Math.min(100, Number(pct ?? 50)));
    document.getElementById(valId).textContent = `${p.toFixed(0)}%`;
    document.getElementById(dotId).style.left = `${p}%`;
  };
  setGauge('gCommVal', 'gCommDot', m.comm_cot_3y);
  setGauge('gLargeVal', 'gLargeDot', m.large_cot_3y);
  setGauge('gSmallVal', 'gSmallDot', m.small_cot_3y);

  // Combined Verdict card (reconciles Legacy + TFF when both exist)
  const combCard = document.getElementById('combinedCard');
  const comb = a.combined;
  if (comb) {
    combCard.style.display = 'block';
    const cb = document.getElementById('combinedBadge');
    cb.className = `bias-badge bias-${comb.bias || 'neutral'}`;
    cb.textContent = (comb.bias || 'neutral').toUpperCase();
    document.getElementById('combinedTitle').textContent = comb.label || '';
    document.getElementById('combinedSummary').textContent = comb.summary || '';
  } else {
    combCard.style.display = 'none';
  }

  // Institutional (TFF) summary card
  const tffCard = document.getElementById('tffCard');
  const inst = a.institutional;
  if (inst && inst.metrics) {
    tffCard.style.display = 'block';
    const tb = document.getElementById('tffToneBadge');
    tb.className = `bias-badge bias-${inst.tone || 'neutral'}`;
    tb.textContent = (inst.tone || 'neutral').toUpperCase();
    document.getElementById('tffHeadline').textContent = inst.headline || '';
    document.getElementById('tffPlain').textContent = inst.plain_english || '';
    setGauge('gAmVal', 'gAmDot', inst.metrics.asset_mgr_cot_3y);
    setGauge('gLmVal', 'gLmDot', inst.metrics.lev_money_cot_3y);
  } else {
    tffCard.style.display = 'none';
  }

  const dEl = document.getElementById('driversList');
  dEl.innerHTML = (a.drivers || []).map(d => `
    <div class="driver-item">
      <div class="driver-top">
        <span class="driver-title">${d.title}</span>
        <span class="driver-tag bias-${d.tone || 'neutral'}">${d.tag}</span>
      </div>
      <div class="driver-detail">${d.detail}</div>
    </div>
  `).join('');
}

function renderRadar() {
  const body = document.getElementById('radarBody');
  const rows = state.radar.filter(r => {
    if (state.radarGroup !== 'ALL' && r.group !== state.radarGroup) return false;
    if (state.radarBias !== 'ALL' && r.bias !== state.radarBias) return false;
    return true;
  });
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="8" style="text-align:center;color:var(--dim);padding:28px;">No markets match current filters.</td></tr>`;
    return;
  }
  body.innerHTML = rows.map(r => `
    <tr data-sym="${r.symbol}">
      <td><strong>${r.name}</strong> <span class="mono" style="color:var(--dim)">(${r.symbol})</span></td>
      <td class="mono" style="color:var(--muted);font-size:11px;">${r.group}</td>
      <td><span class="bias-badge bias-${r.bias}" style="margin-right:6px;">${r.bias}</span>${r.verdict}</td>
      <td class="mono">${r.conviction}</td>
      <td class="mono ${r.large_cot_3y >= 80 ? 'num-neg' : (r.large_cot_3y <= 20 ? 'num-pos' : '')}">${r.large_cot_3y.toFixed(0)}%</td>
      <td class="mono ${r.comm_cot_3y >= 80 ? 'num-pos' : (r.comm_cot_3y <= 20 ? 'num-neg' : '')}">${r.comm_cot_3y.toFixed(0)}%</td>
      <td class="mono">${fmtSigned(r.large_net)}</td>
      <td class="mono ${r.large_chg_4w >= 0 ? 'num-pos' : 'num-neg'}">${fmtPlus(r.large_chg_4w)}</td>
    </tr>
  `).join('');
  body.querySelectorAll('tr[data-sym]').forEach(tr => {
    tr.addEventListener('click', () => {
      switchView('chart');
      selectMarket(tr.dataset.sym);
    });
  });
}

/* ==================== HIGH-DPI CANVAS CHARTS ==================== */
function setupCanvas(canvas) {
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(200, Math.floor(rect.width - 20));
  const h = Math.max(100, Math.floor(rect.height - 8));
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

const PAD = { left: 62, right: 16, top: 14, bottom: 32 };

function getActiveSeries() {
  if (!state.payload) return [];
  if (state.reportMode === 'tff' && state.payload.has_tff && state.payload.tff_series && state.payload.tff_series.length) {
    return state.payload.tff_series;
  }
  return state.payload.series || [];
}

function drawAllCharts() {
  const series = getActiveSeries();
  if (!series.length) return;
  drawNetChart(series);
  drawOiChart(series);
}

function drawNetChart(series) {
  const canvas = document.getElementById('netCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const plotW = w - PAD.left - PAD.right;
  const plotH = h - PAD.top - PAD.bottom;
  const n = series.length;
  const isTff = state.reportMode === 'tff' && state.payload && state.payload.has_tff;

  // Compute Y min/max across active series + ranges
  let yMin = 0, yMax = 0;
  for (const r of series) {
    if (isTff) {
      if (state.show.asset_mgr) { yMin = Math.min(yMin, r.asset_mgr_net); yMax = Math.max(yMax, r.asset_mgr_net); }
      if (state.show.lev_money) { yMin = Math.min(yMin, r.lev_money_net); yMax = Math.max(yMax, r.lev_money_net); }
      if (state.show.dealer)    { yMin = Math.min(yMin, r.dealer_net);    yMax = Math.max(yMax, r.dealer_net); }
      if (state.show.r3y && state.show.asset_mgr) { yMin = Math.min(yMin, r.asset_mgr_min_3y); yMax = Math.max(yMax, r.asset_mgr_max_3y); }
      if (state.show.r1y && state.show.asset_mgr) { yMin = Math.min(yMin, r.asset_mgr_min_1y); yMax = Math.max(yMax, r.asset_mgr_max_1y); }
    } else {
      if (state.show.large) { yMin = Math.min(yMin, r.large_net); yMax = Math.max(yMax, r.large_net); }
      if (state.show.comm)  { yMin = Math.min(yMin, r.comm_net);  yMax = Math.max(yMax, r.comm_net); }
      if (state.show.small) { yMin = Math.min(yMin, r.small_net); yMax = Math.max(yMax, r.small_net); }
      if (state.show.r3y && state.show.large) { yMin = Math.min(yMin, r.large_min_3y); yMax = Math.max(yMax, r.large_max_3y); }
      if (state.show.r1y && state.show.large) { yMin = Math.min(yMin, r.large_min_1y); yMax = Math.max(yMax, r.large_max_1y); }
    }
  }
  // Compute clean round Y-axis ticks (1, 2, 2.5, 5 x 10^n)
  const rawSpan = Math.max(1000, yMax - yMin);
  const rawStep = rawSpan / 4.5;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const norm = rawStep / mag;
  const niceMult = norm <= 1 ? 1 : (norm <= 2 ? 2 : (norm <= 2.5 ? 2.5 : (norm <= 5 ? 5 : 10)));
  const step = niceMult * mag;
  yMin = Math.floor(yMin / step) * step;
  yMax = Math.ceil(yMax / step) * step;
  if (yMin === yMax) { yMin -= step; yMax += step; }

  const yToPx = v => PAD.top + plotH * (1 - (v - yMin) / (yMax - yMin));
  const xStep = plotW / Math.max(1, n);
  const xCenter = i => PAD.left + (i + 0.5) * xStep;

  // Gridlines & Y labels
  ctx.font = '10.5px "JetBrains Mono", monospace';
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let val = yMin; val <= yMax + step * 0.01; val += step) {
    const cleanVal = Math.abs(val) < step * 1e-6 ? 0 : Math.round(val);
    const py = yToPx(cleanVal);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(PAD.left, py); ctx.lineTo(w - PAD.right, py); ctx.stroke();
    ctx.fillText(fmtSigned(cleanVal), PAD.left - 8, py);
  }

  // Shaded 3Y & 1Y range envelopes (Large Specs)
  const drawBand = (minKey, maxKey, fillStyle) => {
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = xCenter(i), y = yToPx(series[i][maxKey]);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    for (let i = n - 1; i >= 0; i--) {
      ctx.lineTo(xCenter(i), yToPx(series[i][minKey]));
    }
    ctx.closePath();
    ctx.fillStyle = fillStyle;
    ctx.fill();
  };
  if (isTff) {
    if (state.show.r3y && state.show.asset_mgr) drawBand('asset_mgr_min_3y', 'asset_mgr_max_3y', 'rgba(16, 185, 129, 0.08)');
    if (state.show.r1y && state.show.asset_mgr) drawBand('asset_mgr_min_1y', 'asset_mgr_max_1y', 'rgba(16, 185, 129, 0.14)');
  } else {
    if (state.show.r3y && state.show.large) drawBand('large_min_3y', 'large_max_3y', 'rgba(96, 165, 250, 0.08)');
    if (state.show.r1y && state.show.large) drawBand('large_min_1y', 'large_max_1y', 'rgba(96, 165, 250, 0.14)');
  }

  // Zero line
  const zeroY = yToPx(0);
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.28)';
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(PAD.left, zeroY); ctx.lineTo(w - PAD.right, zeroY); ctx.stroke();

  // Grouped bars
  const active = [];
  if (isTff) {
    if (state.show.asset_mgr) active.push({ key: 'asset_mgr_net', color: '#10b981' });
    if (state.show.lev_money) active.push({ key: 'lev_money_net', color: '#a855f7' });
    if (state.show.dealer)    active.push({ key: 'dealer_net',    color: '#60a5fa' });
  } else {
    if (state.show.large) active.push({ key: 'large_net', color: '#60a5fa' });
    if (state.show.comm)  active.push({ key: 'comm_net',  color: '#f87171' });
    if (state.show.small) active.push({ key: 'small_net', color: '#eab308' });
  }

  const groupW = Math.max(2, Math.min(18, xStep * 0.72));
  const barW = Math.max(1, groupW / Math.max(1, active.length));

  for (let i = 0; i < n; i++) {
    const cx = xCenter(i);
    if (i === state.hoverIdx) {
      ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
      ctx.fillRect(cx - xStep / 2, PAD.top, xStep, plotH);
    }
    const startX = cx - (barW * active.length) / 2;
    active.forEach((s, idx) => {
      const val = series[i][s.key];
      const py = yToPx(val);
      const top = Math.min(py, zeroY);
      const bh = Math.max(1, Math.abs(py - zeroY));
      ctx.fillStyle = s.color;
      ctx.globalAlpha = (state.hoverIdx === -1 || state.hoverIdx === i) ? 0.92 : 0.65;
      ctx.fillRect(startX + idx * barW, top, Math.max(1, barW - 0.6), bh);
    });
  }
  ctx.globalAlpha = 1.0;

  // X-axis date ticks
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const labelCount = Math.min(9, Math.max(4, Math.floor(plotW / 95)));
  const stride = Math.max(1, Math.floor(n / labelCount));
  for (let i = 0; i < n; i += stride) {
    ctx.fillText(series[i].date, xCenter(i), h - PAD.bottom + 8);
  }
}

function drawOiChart(series) {
  const canvas = document.getElementById('oiCanvas');
  const { ctx, w, h } = setupCanvas(canvas);
  ctx.clearRect(0, 0, w, h);

  const plotW = w - PAD.left - PAD.right;
  const plotH = h - 10 - 20;
  const n = series.length;
  let maxOi = 1;
  for (const r of series) maxOi = Math.max(maxOi, r.open_interest);
  maxOi *= 1.08;

  const yToPx = v => 10 + plotH * (1 - v / maxOi);
  const xStep = plotW / Math.max(1, n);
  const xCenter = i => PAD.left + (i + 0.5) * xStep;

  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let t = 0; t <= 3; t++) {
    const val = maxOi * (t / 3);
    const py = yToPx(val);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.07)';
    ctx.beginPath(); ctx.moveTo(PAD.left, py); ctx.lineTo(w - PAD.right, py); ctx.stroke();
    if (t > 0) ctx.fillText(fmtCompact(val), PAD.left - 8, py);
  }

  const barW = Math.max(1.5, xStep * 0.72);
  const baseY = yToPx(0);
  for (let i = 0; i < n; i++) {
    const cx = xCenter(i);
    const py = yToPx(series[i].open_interest);
    ctx.fillStyle = (i === state.hoverIdx) ? '#4ade80' : '#365242';
    ctx.fillRect(cx - barW / 2, py, barW, Math.max(1, baseY - py));
  }
}

function bindHover(canvasId) {
  const canvas = document.getElementById(canvasId);
  const tt = document.getElementById('cotTooltip');
  canvas.addEventListener('mousemove', e => {
    const series = getActiveSeries();
    if (!series.length) return;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const plotW = rect.width - PAD.left - PAD.right;
    const n = series.length;
    const idx = Math.floor(((mx - PAD.left) / plotW) * n);
    if (idx < 0 || idx >= n) {
      if (state.hoverIdx !== -1) { state.hoverIdx = -1; drawAllCharts(); }
      tt.style.display = 'none';
      return;
    }
    if (state.hoverIdx !== idx) {
      state.hoverIdx = idx;
      drawAllCharts();
    }
    const r = series[idx];
    const isTff = state.reportMode === 'tff' && state.payload && state.payload.has_tff;
    tt.innerHTML = isTff ? `
      <div class="tt-date">${r.date} (TFF)</div>
      <div class="tt-row"><span style="color:#10b981">Asset Mgrs</span><span>${fmtSigned(r.asset_mgr_net)} (${r.asset_mgr_cot_3y}%)</span></div>
      <div class="tt-row" style="color:var(--dim);font-size:10.5px;"><span>  L / S</span><span>${r.asset_mgr_long.toLocaleString()} / ${r.asset_mgr_short.toLocaleString()}</span></div>
      <div class="tt-row"><span style="color:#a855f7">Hedge Funds</span><span>${fmtSigned(r.lev_money_net)} (${r.lev_money_cot_3y}%)</span></div>
      <div class="tt-row" style="color:var(--dim);font-size:10.5px;"><span>  L / S</span><span>${r.lev_money_long.toLocaleString()} / ${r.lev_money_short.toLocaleString()}</span></div>
      <div class="tt-row"><span style="color:#60a5fa">Dealers</span><span>${fmtSigned(r.dealer_net)} (${r.dealer_cot_3y}%)</span></div>
      <div class="tt-row" style="margin-top:5px;border-top:1px solid var(--border);padding-top:4px;"><span style="color:#4ade80">Open Interest</span><span>${r.open_interest.toLocaleString()}</span></div>
    ` : `
      <div class="tt-date">${r.date}</div>
      <div class="tt-row"><span style="color:var(--blue)">Large Specs</span><span>${fmtSigned(r.large_net)} (${r.large_cot_3y}%)</span></div>
      <div class="tt-row" style="color:var(--dim);font-size:10.5px;"><span>  L / S</span><span>${r.large_long.toLocaleString()} / ${r.large_short.toLocaleString()}</span></div>
      <div class="tt-row"><span style="color:var(--coral)">Commercials</span><span>${fmtSigned(r.comm_net)} (${r.comm_cot_3y}%)</span></div>
      <div class="tt-row"><span style="color:var(--gold)">Small Specs</span><span>${fmtSigned(r.small_net)} (${r.small_cot_3y}%)</span></div>
      <div class="tt-row" style="margin-top:5px;border-top:1px solid var(--border);padding-top:4px;"><span style="color:#4ade80">Open Interest</span><span>${r.open_interest.toLocaleString()}</span></div>
    `;
    tt.style.display = 'block';
    const left = Math.min(window.innerWidth - 250, e.clientX + 16);
    const top = Math.max(12, Math.min(window.innerHeight - 190, e.clientY - 20));
    tt.style.left = left + 'px';
    tt.style.top = top + 'px';
  });
  canvas.addEventListener('mouseleave', () => {
    state.hoverIdx = -1;
    tt.style.display = 'none';
    drawAllCharts();
  });
}

/* ==================== UI EVENTS ==================== */
function openMarketMenu() {
  document.getElementById('marketMenu').classList.add('open');
  const inp = document.getElementById('marketSearch');
  inp.focus();
  inp.select();
}
function closeMarketMenu() {
  document.getElementById('marketMenu').classList.remove('open');
}

document.getElementById('marketBtn').addEventListener('click', e => {
  e.stopPropagation();
  const menu = document.getElementById('marketMenu');
  if (menu.classList.contains('open')) closeMarketMenu(); else openMarketMenu();
});
document.addEventListener('click', e => {
  if (!document.getElementById('marketPicker').contains(e.target)) closeMarketMenu();
});
document.getElementById('marketSearch').addEventListener('input', e => renderMarketList(e.target.value));

document.querySelectorAll('#tfGroup .tf-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#tfGroup .tf-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.years = Number(btn.dataset.years);
    loadContract(state.symbol, state.years);
  });
});

document.querySelectorAll('#reportModeGroup .tf-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    state.reportMode = btn.dataset.mode;
    state.hoverIdx = -1;
    syncReportModeUI();
    drawAllCharts();
  });
});

document.querySelectorAll('.leg-pill').forEach(pill => {
  pill.addEventListener('click', () => {
    const k = pill.dataset.series;
    state.show[k] = !state.show[k];
    pill.classList.toggle('off', !state.show[k]);
    drawAllCharts();
  });
});
document.getElementById('chk3yRange').addEventListener('change', e => { state.show.r3y = e.target.checked; drawAllCharts(); });
document.getElementById('chk1yRange').addEventListener('change', e => { state.show.r1y = e.target.checked; drawAllCharts(); });

async function loadBreadth(forceRecompute = false) {
  try {
    const url = forceRecompute ? '/api/breadth/recompute' : '/api/breadth';
    const opts = forceRecompute ? { method: 'POST' } : {};
    const res = await fetch(url, opts);
    const data = await res.json();
    if (data.error) throw new Error(data.error);
    state.breadth = data;
    renderBreadth(data);
  } catch (err) {
    document.getElementById('breadthBody').innerHTML =
      `<tr><td colspan="17" style="color:var(--red);padding:24px;">${err}</td></tr>`;
  }
}

function renderBreadth(data) {
  const interp = data.interpretation || {};
  const badge = document.getElementById('breadthBiasBadge');
  badge.className = `bias-badge bias-${interp.bias || 'neutral'}`;
  badge.textContent = (interp.bias || 'neutral').toUpperCase();
  document.getElementById('breadthRegimeTitle').textContent = interp.regime || 'Market Breadth';
  document.getElementById('breadthDatePill').textContent = data.latest_date ? `As of ${data.latest_date}` : '';
  document.getElementById('breadthSummaryText').textContent = interp.summary || '';
  document.getElementById('breadthBenchHdr').textContent = data.bench_label || 'SPY';

  const evoEl = document.getElementById('breadthEvoGrid');
  evoEl.innerHTML = (interp.evolution || []).map(e => `
    <div class="evo-pill">
      <div class="evo-lbl">${e.label}</div>
      <div class="evo-val" style="color:${e.tone === 'bullish' ? '#34d399' : (e.tone === 'bearish' ? '#f87171' : (e.tone === 'caution' ? '#fbbf24' : '#f1f5f9'))}">${e.value}</div>
      <div class="evo-delta">${e.delta}</div>
    </div>
  `).join('');

  const rows = data.rows || [];
  if (rows.length) {
    const latest = rows[0];
    const adTot = Math.max(1, (latest.advancing || 0) + (latest.declining || 0));
    const advPct = (100 * (latest.advancing || 0) / adTot);
    const decPct = 100 - advPct;
    const hlTot = Math.max(1, (latest.new_high_52w || 0) + (latest.new_low_52w || 0));
    const nhPct = (100 * (latest.new_high_52w || 0) / hlTot);
    const nlPct = 100 - nhPct;
    document.getElementById('breadthBarsRow').style.display = 'flex';
    document.getElementById('advLbl').textContent = `Advancing ${advPct.toFixed(1)}% (${(latest.advancing||0).toLocaleString()})`;
    document.getElementById('decLbl').textContent = `Declining ${decPct.toFixed(1)}% (${(latest.declining||0).toLocaleString()})`;
    document.getElementById('advBar').style.width = `${advPct}%`;
    document.getElementById('decBar').style.width = `${decPct}%`;
    document.getElementById('nhLbl').textContent = `52W High ${nhPct.toFixed(1)}% (${(latest.new_high_52w||0).toLocaleString()})`;
    document.getElementById('nlLbl').textContent = `52W Low ${nlPct.toFixed(1)}% (${(latest.new_low_52w||0).toLocaleString()})`;
    document.getElementById('nhBar').style.width = `${nhPct}%`;
    document.getElementById('nlBar').style.width = `${nlPct}%`;
  }

  const clsUp4 = v => v >= 700 ? 'c-g3' : (v >= 400 ? 'c-g2' : (v >= 280 ? 'c-g1' : ''));
  const clsDn4 = v => v >= 700 ? 'c-r3' : (v >= 400 ? 'c-r2' : (v >= 280 ? 'c-r1' : ''));
  const clsR5  = v => v >= 2.5 ? 'c-g3' : (v >= 1.5 ? 'c-g2' : (v >= 1.15 ? 'c-g1' : (v <= 0.5 ? 'c-r3' : (v <= 0.85 ? 'c-r2' : (v < 1.0 ? 'c-r1' : '')))));
  const clsR10 = v => v >= 1.8 ? 'c-g3' : (v >= 1.25 ? 'c-g2' : (v >= 1.05 ? 'c-g1' : (v <= 0.65 ? 'c-r3' : (v <= 0.85 ? 'c-r2' : (v < 1.0 ? 'c-r1' : '')))));
  const clsUpQ = (u, d) => u >= 450 ? 'c-g2' : (u > d * 1.4 ? 'c-g1' : '');
  const clsDnQ = (d, u) => d >= 550 ? 'c-r3' : (d >= 380 ? 'c-r2' : (d > u * 1.5 ? 'c-r1' : ''));
  const clsUpM = v => v >= 220 ? 'c-g2' : (v >= 150 ? 'c-g1' : '');
  const clsDnM = v => v >= 350 ? 'c-r3' : (v >= 220 ? 'c-r2' : (v >= 150 ? 'c-r1' : ''));
  const clsDn50 = v => v >= 30 ? 'c-r3' : (v >= 18 ? 'c-r1' : '');
  const clsUp34 = (u, d) => u >= 800 ? 'c-g2' : (u > d * 1.2 ? 'c-g1' : '');
  const clsDn34 = (d, u) => d >= 850 ? 'c-r3' : (d >= 600 ? 'c-r2' : (d > u * 1.2 ? 'c-r1' : ''));
  const clsP50  = v => v >= 70 ? 'c-g2' : (v <= 30 ? 'c-r3' : (v <= 38 ? 'c-r1' : ''));

  const body = document.getElementById('breadthBody');
  if (!rows.length) {
    body.innerHTML = `<tr><td colspan="17" style="padding:32px;color:var(--dim);">No breadth rows available.</td></tr>`;
    return;
  }
  body.innerHTML = rows.map(r => `
    <tr>
      <td style="text-align:left;padding-left:10px;color:#e2e8f0;font-weight:600;">${r.date}</td>
      <td class="${clsUp4(r.up_4pct)}">${r.up_4pct}</td>
      <td class="${clsDn4(r.down_4pct)}">${r.down_4pct}</td>
      <td class="${clsR5(r.ratio_5d)}">${Number(r.ratio_5d).toFixed(2)}</td>
      <td class="${clsR10(r.ratio_10d)}">${Number(r.ratio_10d).toFixed(2)}</td>
      <td class="${clsUpQ(r.up_25_q, r.down_25_q)}">${r.up_25_q}</td>
      <td class="${clsDnQ(r.down_25_q, r.up_25_q)}">${r.down_25_q}</td>
      <td class="${clsUpM(r.up_25_m)}">${r.up_25_m}</td>
      <td class="${clsDnM(r.down_25_m)}">${r.down_25_m}</td>
      <td>${r.up_50_m}</td>
      <td class="${clsDn50(r.down_50_m)}">${r.down_50_m}</td>
      <td class="${clsUp34(r.up_13_34d, r.down_13_34d)}">${r.up_13_34d}</td>
      <td class="${clsDn34(r.down_13_34d, r.up_13_34d)}">${r.down_13_34d}</td>
      <td>${r.ext_10x_atr}</td>
      <td class="${clsP50(r.pct_above_50dma)}">${Number(r.pct_above_50dma).toFixed(1)}%</td>
      <td style="color:var(--muted);">${(r.universe_size || 0).toLocaleString()}</td>
      <td style="color:#e2e8f0;">${r.spx_close != null ? Number(r.spx_close).toLocaleString(undefined, {minimumFractionDigits:2, maximumFractionDigits:2}) : '—'}</td>
    </tr>
  `).join('');

  renderMovers20(data);
}

/* ==================== 20%-IN-5D BREADTH PANEL ==================== */
function getMovers20Sessions() {
  const m = state.breadth && state.breadth.movers_20pct;
  return (m && Array.isArray(m.sessions)) ? m.sessions : [];
}

function getSelectedM20Session() {
  const sessions = getMovers20Sessions();
  if (!sessions.length) return null;
  const found = sessions.find(s => s.date === state.m20SessionDate);
  if (found) return found;
  const latest = sessions[sessions.length - 1];
  state.m20SessionDate = latest.date;
  return latest;
}

function updateM20StatusStrip(sessionObj) {
  if (!sessionObj) return;
  document.getElementById('m20StatusDate').textContent = sessionObj.date || '—';
  document.getElementById('m20UpPill').textContent = `Up ≥20% · ${sessionObj.up_count ?? 0}`;
  document.getElementById('m20DnPill').textContent = `Down ≥20% · ${sessionObj.down_count ?? 0}`;
  document.getElementById('m20SpyLbl').textContent = sessionObj.spy_close != null
    ? `SPY $${Number(sessionObj.spy_close).toFixed(3)}`
    : 'SPY —';
  document.getElementById('m20TrackedLbl').textContent = `${(sessionObj.tracked_count || 0).toLocaleString()} currently tracked stocks`;
}

function renderMovers20(data) {
  const sessions = getMovers20Sessions();
  const selEl = document.getElementById('m20SessionSelect');
  if (!sessions.length) {
    selEl.innerHTML = '<option value="">No sessions</option>';
    document.getElementById('m20TableBody').innerHTML =
      '<tr><td colspan="6" style="padding:28px;text-align:center;color:var(--muted);">No 20%-in-5D breadth data available yet. Click ↻ Recompute Breadth.</td></tr>';
    return;
  }

  const cur = getSelectedM20Session();
  // Newest first in dropdown
  selEl.innerHTML = [...sessions].reverse().map(s =>
    `<option value="${s.date}"${s.date === cur.date ? ' selected' : ''}>${s.date} · ${s.up_count} up · ${s.down_count} down</option>`
  ).join('');

  document.getElementById('m20BtnUp').textContent = `Up ≥20% (${cur.up_count})`;
  document.getElementById('m20BtnDn').textContent = `Down ≥20% (${cur.down_count})`;
  document.getElementById('m20BtnBoth').textContent = `Both (${cur.up_count + cur.down_count})`;
  document.getElementById('m20CompareLbl').textContent = `Compared with ${cur.compare_date || '—'} · Select a ticker for its chart`;

  const displayIdx = (state.m20HoverIdx >= 0 && state.m20HoverIdx < sessions.length)
    ? state.m20HoverIdx
    : sessions.findIndex(s => s.date === cur.date);
  updateM20StatusStrip(sessions[displayIdx >= 0 ? displayIdx : sessions.length - 1]);

  renderM20Table(cur);
  if (state.breadthSubView === 'movers20') {
    requestAnimationFrame(() => drawMovers20Chart());
  }
}

function renderM20Table(sessionObj) {
  const body = document.getElementById('m20TableBody');
  const cur = sessionObj || getSelectedM20Session();
  if (!cur) return;

  let items = [];
  if (state.m20Filter === 'up') items = [...(cur.up_movers || [])];
  else if (state.m20Filter === 'down') items = [...(cur.down_movers || [])];
  else items = [...(cur.up_movers || []), ...(cur.down_movers || [])];

  const key = state.m20SortKey || 'gain_5d_pct';
  const asc = Boolean(state.m20SortAsc);
  items.sort((a, b) => {
    const va = a[key], vb = b[key];
    let cmp = 0;
    if (typeof va === 'number' && typeof vb === 'number') cmp = va - vb;
    else cmp = String(va || '').localeCompare(String(vb || ''));
    return asc ? cmp : -cmp;
  });

  // Update header sort arrows
  const labels = {
    symbol: 'Ticker',
    company: 'Company',
    price: 'Price',
    price_5d_ago: '5D ago',
    gain_5d_pct: '5D gain',
    prior_3d_min_vol: 'Prior 3D min vol',
  };
  document.querySelectorAll('#m20Table thead th[data-sort]').forEach(th => {
    const k = th.dataset.sort;
    const arrow = (k === key) ? (asc ? ' ↑' : ' ↓') : '';
    th.textContent = labels[k] + arrow;
  });

  if (!items.length) {
    body.innerHTML = '<tr><td colspan="6" style="padding:28px;text-align:center;color:var(--muted);">No stocks matched ≥20% filter on this session.</td></tr>';
    return;
  }

  body.innerHTML = items.map(it => {
    const pos = Number(it.gain_5d_pct) >= 0;
    const gainStr = `${pos ? '+' : ''}${Number(it.gain_5d_pct).toFixed(2)}%`;
    return `
      <tr data-sym="${it.symbol}" data-gain="${it.gain_5d_pct}" data-px="${it.price}" data-p5="${it.price_5d_ago}">
        <td class="sym">${it.symbol}</td>
        <td class="comp" title="${(it.company || '').replace(/"/g, '&quot;')}">${it.company || '—'}</td>
        <td class="num">$${Number(it.price).toFixed(3).replace(/0$/, '')}</td>
        <td class="num" style="color:var(--muted);">$${Number(it.price_5d_ago).toFixed(2)}</td>
        <td class="num ${pos ? 'num-pos' : 'num-neg'}" style="font-weight:700;">${gainStr}</td>
        <td class="num" style="color:#cbd5e1;">${Number(it.prior_3d_min_vol || 0).toLocaleString()}</td>
      </tr>
    `;
  }).join('');

  body.querySelectorAll('tr[data-sym]').forEach(tr => {
    tr.addEventListener('click', () => {
      openM20TickerModal(
        tr.dataset.sym,
        cur.date,
        cur.compare_date,
        Number(tr.dataset.px),
        Number(tr.dataset.p5),
        Number(tr.dataset.gain)
      );
    });
  });
}

function drawMovers20Chart() {
  const sessions = getMovers20Sessions();
  const canvas = document.getElementById('movers20Canvas');
  if (!canvas || !sessions.length) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return;

  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(rect.width);
  const h = Math.floor(rect.height);
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const n = sessions.length;
  const padL = 16, padR = 16, padTop = 10, padBot = 24;
  const plotW = w - padL - padR;
  const xStep = plotW / Math.max(1, n);
  const xCenter = i => padL + (i + 0.5) * xStep;

  const selIdx = sessions.findIndex(s => s.date === state.m20SessionDate);
  const activeIdx = selIdx >= 0 ? selIdx : n - 1;

  // Highlight selected column + hover column
  if (activeIdx >= 0) {
    ctx.fillStyle = 'rgba(245, 158, 11, 0.13)';
    ctx.fillRect(padL + activeIdx * xStep, padTop, xStep, h - padTop - padBot);
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL + activeIdx * xStep + 0.5, padTop, xStep - 1, h - padTop - padBot);
  }
  if (state.m20HoverIdx >= 0 && state.m20HoverIdx < n && state.m20HoverIdx !== activeIdx) {
    ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
    ctx.fillRect(padL + state.m20HoverIdx * xStep, padTop, xStep, h - padTop - padBot);
  }

  // Band geometry: top SPY line (28%), middle Up bars (34%), bottom Down bars (34%)
  const usableH = h - padTop - padBot;
  const spyTop = padTop + 4, spyBot = padTop + usableH * 0.27;
  const upTop = spyBot + 18, upBase = padTop + usableH * 0.63;
  const dnTop = upBase + 20, dnBase = padTop + usableH;

  // Subtle band dividers
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
  ctx.lineWidth = 1;
  [spyBot + 4, upBase + 2, dnBase].forEach(y => {
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
  });

  // 1. SPY line
  const spyVals = sessions.map(s => s.spy_close).filter(v => v != null && Number.isFinite(v));
  if (spyVals.length >= 2) {
    let sMin = Math.min(...spyVals), sMax = Math.max(...spyVals);
    if (sMax === sMin) { sMin -= 1; sMax += 1; }
    const sPad = (sMax - sMin) * 0.12;
    sMin -= sPad; sMax += sPad;
    const spyY = v => spyBot - ((v - sMin) / (sMax - sMin)) * (spyBot - spyTop);

    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = sessions[i].spy_close;
      if (v == null || !Number.isFinite(v)) continue;
      const x = xCenter(i), y = spyY(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();

    const dotIdx = (state.m20HoverIdx >= 0 && state.m20HoverIdx < n) ? state.m20HoverIdx : activeIdx;
    const dv = sessions[dotIdx] && sessions[dotIdx].spy_close;
    if (dv != null && Number.isFinite(dv)) {
      ctx.fillStyle = '#38bdf8';
      ctx.beginPath();
      ctx.arc(xCenter(dotIdx), spyY(dv), 3.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  // 2. Green Up >=20% bars + counts
  const maxUp = Math.max(10, ...sessions.map(s => s.up_count || 0));
  const maxDn = Math.max(10, ...sessions.map(s => s.down_count || 0));
  const barW = Math.max(4, Math.min(24, xStep * 0.62));
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'bottom';

  for (let i = 0; i < n; i++) {
    const cx = xCenter(i);
    const isSel = i === activeIdx;
    const isHov = i === state.m20HoverIdx;

    const u = sessions[i].up_count || 0;
    const uh = u > 0 ? Math.max(2, (u / maxUp) * (upBase - upTop)) : 0;
    ctx.fillStyle = isSel ? '#4ade80' : (isHov ? '#34d399' : '#22c55e');
    if (uh > 0) ctx.fillRect(cx - barW / 2, upBase - uh, barW, uh);
    ctx.fillStyle = isSel ? '#fbbf24' : '#cbd5e1';
    ctx.fillText(String(u), cx, upBase - uh - 3);

    const d = sessions[i].down_count || 0;
    const dh = d > 0 ? Math.max(2, (d / maxDn) * (dnBase - dnTop)) : 0;
    ctx.fillStyle = isSel ? '#f87171' : (isHov ? '#ef4444' : '#dc2626');
    if (dh > 0) ctx.fillRect(cx - barW / 2, dnBase - dh, barW, dh);
    ctx.fillStyle = isSel ? '#fbbf24' : '#cbd5e1';
    ctx.fillText(String(d), cx, dnBase - dh - 3);
  }

  // 3. X-axis MM/DD labels
  ctx.textBaseline = 'top';
  const targetTicks = Math.min(n, Math.max(5, Math.floor(plotW / 70)));
  const stride = Math.max(1, Math.floor(n / targetTicks));
  for (let i = 0; i < n; i++) {
    if (i % stride === 0 || i === activeIdx) {
      if (i !== activeIdx && Math.abs(i - activeIdx) < Math.max(1, Math.floor(stride * 0.55))) continue;
      const mmdd = String(sessions[i].date || '').slice(5).replace('-', '/');
      ctx.fillStyle = (i === activeIdx) ? '#f59e0b' : '#64748b';
      ctx.font = (i === activeIdx) ? 'bold 10.5px "JetBrains Mono", monospace' : '10px "JetBrains Mono", monospace';
      ctx.fillText(mmdd, xCenter(i), dnBase + 6);
    }
  }
}

function bindMovers20CanvasEvents() {
  const canvas = document.getElementById('movers20Canvas');
  if (!canvas) return;
  const idxFromEvent = e => {
    const sessions = getMovers20Sessions();
    if (!sessions.length) return -1;
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const padL = 16, padR = 16;
    const plotW = Math.max(1, rect.width - padL - padR);
    const idx = Math.floor(((mx - padL) / plotW) * sessions.length);
    return (idx >= 0 && idx < sessions.length) ? idx : -1;
  };
  canvas.addEventListener('mousemove', e => {
    const idx = idxFromEvent(e);
    if (idx !== state.m20HoverIdx) {
      state.m20HoverIdx = idx;
      const sessions = getMovers20Sessions();
      if (idx >= 0 && sessions[idx]) updateM20StatusStrip(sessions[idx]);
      drawMovers20Chart();
    }
  });
  canvas.addEventListener('mouseleave', () => {
    if (state.m20HoverIdx !== -1) {
      state.m20HoverIdx = -1;
      const cur = getSelectedM20Session();
      if (cur) updateM20StatusStrip(cur);
      drawMovers20Chart();
    }
  });
  canvas.addEventListener('click', e => {
    const idx = idxFromEvent(e);
    const sessions = getMovers20Sessions();
    if (idx >= 0 && sessions[idx]) {
      state.m20SessionDate = sessions[idx].date;
      state.m20HoverIdx = -1;
      renderMovers20(state.breadth);
    }
  });
}

/* ==================== INLINE TICKER CHART MODAL ==================== */
async function openM20TickerModal(sym, focusDate, compareDate, px, px5d, gainPct) {
  const modal = document.getElementById('m20ChartModal');
  modal.classList.add('open');
  document.getElementById('m20ModalSym').textContent = sym;
  document.getElementById('m20ModalComp').textContent = 'Loading…';
  document.getElementById('m20ModalTags').textContent = '';
  const pos = gainPct >= 0;
  const pill = document.getElementById('m20ModalMovePill');
  pill.className = `bias-badge ${pos ? 'bias-bullish' : 'bias-bearish'}`;
  pill.textContent = `$${px5d.toFixed(2)} → $${px.toFixed(2)} (${pos ? '+' : ''}${gainPct.toFixed(2)}%)`;
  document.getElementById('m20ModalWindowInfo').textContent = `${compareDate || ''} → ${focusDate || ''}`;
  document.getElementById('m20ModalLink8789').href = `http://127.0.0.1:8789/?symbol=${encodeURIComponent(sym)}`;
  document.getElementById('m20ModalLinkTv').href = `https://www.tradingview.com/chart/?symbol=${encodeURIComponent(sym)}`;

  try {
    const url = `/api/ticker_chart?symbol=${encodeURIComponent(sym)}&date=${encodeURIComponent(focusDate || '')}&compare_date=${encodeURIComponent(compareDate || '')}&bars=120`;
    const res = await fetch(url);
    const d = await res.json();
    if (d.error) throw new Error(d.error);
    state.m20ChartData = d;
    state.m20ChartHoverIdx = -1;
    document.getElementById('m20ModalComp').textContent = d.company || '';
    const tags = [d.sector, ...(d.themes || []).slice(0, 2)].filter(Boolean).join(' · ');
    document.getElementById('m20ModalTags').textContent = tags ? `(${tags})` : '';
    requestAnimationFrame(() => drawTickerModalChart());
  } catch (err) {
    document.getElementById('m20ModalHoverInfo').textContent = `Chart error: ${err}`;
  }
}

function closeM20TickerModal() {
  document.getElementById('m20ChartModal').classList.remove('open');
  state.m20ChartData = null;
  state.m20ChartHoverIdx = -1;
}

function drawTickerModalChart() {
  const d = state.m20ChartData;
  const canvas = document.getElementById('m20TickerCanvas');
  if (!d || !d.bars || !d.bars.length || !canvas) return;
  const rect = canvas.parentElement.getBoundingClientRect();
  if (rect.width < 40 || rect.height < 40) return;

  const dpr = window.devicePixelRatio || 1;
  const w = Math.floor(rect.width);
  const h = Math.floor(rect.height);
  canvas.width = w * dpr;
  canvas.height = h * dpr;
  canvas.style.width = w + 'px';
  canvas.style.height = h + 'px';
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const bars = d.bars;
  const n = bars.length;
  const padL = 12, padR = 58, padTop = 12, padBot = 24;
  const plotW = w - padL - padR;
  const usableH = h - padTop - padBot;
  const priceBot = padTop + usableH * 0.74;
  const volTop = priceBot + 10;
  const volBot = padTop + usableH;

  let pMin = Infinity, pMax = -Infinity, maxVol = 1;
  for (const b of bars) {
    pMin = Math.min(pMin, b.low);
    pMax = Math.max(pMax, b.high);
    maxVol = Math.max(maxVol, b.volume || 0);
  }
  if (pMax === pMin) { pMin *= 0.98; pMax *= 1.02; }
  const pPad = (pMax - pMin) * 0.08;
  pMin -= pPad; pMax += pPad;

  const yPx = v => priceBot - ((v - pMin) / (pMax - pMin)) * (priceBot - padTop);
  const xStep = plotW / Math.max(1, n);
  const xCtr = i => padL + (i + 0.5) * xStep;

  // 5D comparison window shading
  if (d.compare_date && d.focus_date) {
    let i0 = bars.findIndex(b => b.date >= d.compare_date);
    let i1 = -1;
    for (let i = n - 1; i >= 0; i--) { if (bars[i].date <= d.focus_date) { i1 = i; break; } }
    if (i0 >= 0 && i1 >= i0) {
      ctx.fillStyle = 'rgba(245, 158, 11, 0.11)';
      ctx.fillRect(padL + i0 * xStep, padTop, (i1 - i0 + 1) * xStep, usableH);
    }
  }

  // Price gridlines & right-side labels
  ctx.font = '10px "JetBrains Mono", monospace';
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  for (let t = 0; t <= 4; t++) {
    const val = pMin + (pMax - pMin) * (t / 4);
    const py = yPx(val);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(w - padR, py); ctx.stroke();
    ctx.fillStyle = '#64748b';
    ctx.fillText('$' + val.toFixed(2), w - padR + 6, py);
  }

  // Volume bars
  const candleW = Math.max(2, Math.min(10, xStep * 0.65));
  for (let i = 0; i < n; i++) {
    const b = bars[i];
    const cx = xCtr(i);
    const vh = Math.max(1, ((b.volume || 0) / maxVol) * (volBot - volTop));
    ctx.fillStyle = b.close >= b.open ? 'rgba(34, 197, 94, 0.45)' : 'rgba(239, 68, 68, 0.45)';
    ctx.fillRect(cx - candleW / 2, volBot - vh, candleW, vh);
  }

  // Candlesticks
  for (let i = 0; i < n; i++) {
    const b = bars[i];
    const cx = xCtr(i);
    const up = b.close >= b.open;
    const col = up ? '#22c55e' : '#ef4444';
    ctx.strokeStyle = col;
    ctx.fillStyle = col;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(cx, yPx(b.high));
    ctx.lineTo(cx, yPx(b.low));
    ctx.stroke();

    const yo = yPx(b.open), yc = yPx(b.close);
    const top = Math.min(yo, yc);
    const bh = Math.max(1.5, Math.abs(yc - yo));
    ctx.fillRect(cx - candleW / 2, top, candleW, bh);
  }

  // Moving averages (10 EMA cyan, 20 EMA amber, 50 SMA pink)
  const drawMa = (key, color) => {
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = bars[i][key];
      if (v == null || !Number.isFinite(v)) continue;
      const x = xCtr(i), y = yPx(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  drawMa('sma50', '#f472b6');
  drawMa('ema20', '#f59e0b');
  drawMa('ema10', '#22d3ee');

  // X-axis date ticks
  ctx.fillStyle = '#64748b';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const stride = Math.max(1, Math.floor(n / 7));
  for (let i = 0; i < n; i += stride) {
    ctx.fillText(bars[i].date.slice(5), xCtr(i), volBot + 6);
  }

  // Crosshair & readout
  if (state.m20ChartHoverIdx >= 0 && state.m20ChartHoverIdx < n) {
    const b = bars[state.m20ChartHoverIdx];
    const cx = xCtr(state.m20ChartHoverIdx);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.25)';
    ctx.setLineDash([3, 3]);
    ctx.beginPath(); ctx.moveTo(cx, padTop); ctx.lineTo(cx, volBot); ctx.stroke();
    ctx.setLineDash([]);
    document.getElementById('m20ModalHoverInfo').textContent =
      `${b.date} · O:$${b.open.toFixed(2)} H:$${b.high.toFixed(2)} L:$${b.low.toFixed(2)} C:$${b.close.toFixed(2)} · Vol:${b.volume.toLocaleString()}`;
  }
}

function switchBreadthSubView(sub) {
  state.breadthSubView = sub;
  document.querySelectorAll('#breadthSubTabs .view-tab').forEach(b => b.classList.toggle('active', b.dataset.bsub === sub));
  document.getElementById('breadthTablePane').classList.toggle('active', sub === 'table');
  document.getElementById('breadth20Pane').classList.toggle('active', sub === 'movers20');
  if (sub === 'movers20') requestAnimationFrame(() => drawMovers20Chart());
}

function switchView(view) {
  document.querySelectorAll('.view-tab[data-view]').forEach(t => t.classList.toggle('active', t.dataset.view === view));
  document.getElementById('viewChart').classList.toggle('active', view === 'chart');
  document.getElementById('viewRadar').classList.toggle('active', view === 'radar');
  document.getElementById('viewBreadth').classList.toggle('active', view === 'breadth');
  if (view === 'chart') setTimeout(drawAllCharts, 20);
  if (view === 'breadth') {
    if (!state.breadth) loadBreadth(false);
    else if (state.breadthSubView === 'movers20') requestAnimationFrame(() => drawMovers20Chart());
  }
}
document.querySelectorAll('.view-tab[data-view]').forEach(t => t.addEventListener('click', () => switchView(t.dataset.view)));
document.querySelectorAll('#breadthSubTabs .view-tab[data-bsub]').forEach(t => t.addEventListener('click', () => switchBreadthSubView(t.dataset.bsub)));

document.getElementById('m20SessionSelect').addEventListener('change', e => {
  state.m20SessionDate = e.target.value;
  state.m20HoverIdx = -1;
  renderMovers20(state.breadth);
});
document.querySelectorAll('#m20DirFilters .f-pill').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#m20DirFilters .f-pill').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    state.m20Filter = b.dataset.dir;
    if (state.m20Filter === 'down') { state.m20SortKey = 'gain_5d_pct'; state.m20SortAsc = true; }
    else { state.m20SortKey = 'gain_5d_pct'; state.m20SortAsc = false; }
    renderM20Table();
  });
});
document.querySelectorAll('#m20Table thead th[data-sort]').forEach(th => {
  th.addEventListener('click', () => {
    const k = th.dataset.sort;
    if (state.m20SortKey === k) state.m20SortAsc = !state.m20SortAsc;
    else { state.m20SortKey = k; state.m20SortAsc = (k === 'symbol' || k === 'company'); }
    renderM20Table();
  });
});
document.getElementById('m20RefreshBtn').addEventListener('click', () => document.getElementById('recomputeBreadthBtn').click());
document.getElementById('m20ChartModal').addEventListener('click', closeM20TickerModal);
document.getElementById('m20ModalCloseBtn').addEventListener('click', closeM20TickerModal);
document.addEventListener('keydown', e => { if (e.key === 'Escape') closeM20TickerModal(); });
document.getElementById('m20TickerCanvas').addEventListener('mousemove', e => {
  const d = state.m20ChartData;
  if (!d || !d.bars || !d.bars.length) return;
  const rect = e.target.getBoundingClientRect();
  const plotW = Math.max(1, rect.width - 12 - 58);
  const idx = Math.floor(((e.clientX - rect.left - 12) / plotW) * d.bars.length);
  state.m20ChartHoverIdx = (idx >= 0 && idx < d.bars.length) ? idx : -1;
  drawTickerModalChart();
});
document.getElementById('m20TickerCanvas').addEventListener('mouseleave', () => {
  state.m20ChartHoverIdx = -1;
  drawTickerModalChart();
});

document.getElementById('recomputeBreadthBtn').addEventListener('click', async () => {
  const btn = document.getElementById('recomputeBreadthBtn');
  btn.disabled = true;
  btn.textContent = '↻ Computing…';
  try {
    await loadBreadth(true);
  } finally {
    btn.disabled = false;
    btn.textContent = '↻ Recompute Breadth';
  }
});

document.querySelectorAll('#radarGroupFilters .f-pill').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#radarGroupFilters .f-pill').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    state.radarGroup = b.dataset.group;
    renderRadar();
  });
});
document.querySelectorAll('#radarBiasFilters .f-pill').forEach(b => {
  b.addEventListener('click', () => {
    document.querySelectorAll('#radarBiasFilters .f-pill').forEach(x => x.classList.remove('active'));
    b.classList.add('active');
    state.radarBias = b.dataset.bias;
    renderRadar();
  });
});

document.getElementById('refreshBtn').addEventListener('click', async () => {
  const btn = document.getElementById('refreshBtn');
  btn.disabled = true;
  btn.textContent = '↻ Fetching…';
  try {
    await fetch('/api/refresh', { method: 'POST' });
    await loadContract(state.symbol, state.years);
    await loadRadar();
  } finally {
    btn.disabled = false;
    btn.textContent = '↻ Refresh';
  }
});

window.addEventListener('resize', () => {
  drawAllCharts();
  if (state.breadthSubView === 'movers20') drawMovers20Chart();
  if (state.m20ChartData) drawTickerModalChart();
});
bindHover('netCanvas');
bindHover('oiCanvas');
bindMovers20CanvasEvents();
init();
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local CFTC COT Dashboard & Situation Interpreter (Port 8795)")
    parser.add_argument("--port", type=int, default=PORT, help="Port to listen on (default 8795)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind (default 127.0.0.1)")
    args = parser.parse_args()

    # Warm cache on startup so first browser load is instant
    try:
        df = ce.load_cot_data()
        latest = str(df["report_date"].max()) if not df.empty else "none"
        print(f"[serve_cot] Loaded {len(df):,} CFTC COT rows (latest report: {latest})")
    except Exception as exc:
        print(f"[serve_cot] Warning: initial CFTC fetch failed ({exc}); will retry on demand.")

    print(f"[serve_cot] Listening on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
