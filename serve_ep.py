"""EP Review Server — Interactive Historical Episodic Pivot Explorer.

Allows deep-dive review of 8,400+ historical EP events across the active universe:
- 3-Pane Workspace: Left (Events Table) | Center (Full-Height Interactive Chart) | Right (Trade Dossier & Strategy Telemetry)
- Portfolio Strategy Stats for Pinnacle Elite: Win Rate, EV (+1.94 R), Deepest Drawdown (-28.6 R), Total P&L (+630.9 R)
- Trade 1 (Base EP) and Trade 2 (Yellow Re-Entry / Second Leg) simulation & chart markers
- Condition Boosters: Filter by Winning Sectors, Momentum Tailwind, 48H Absorption, Elite Close, 5D Low Support, Yellow Re-Entry
- Sector & Theme Momentum Backdrop (1M/3M Percentiles, Tailwind vs Drag diagnosis)
- 4 Confirmation Windows Stepper (Day 1 Surge, Day 2 18H Gate, Day 3 48H Gate, Day 5 Momentum Leg)
- Playbook Handbook & Rules Guide modal.

Run: .venv/bin/python serve_ep.py --port 8782
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, Response, send_file

import datastore
import indicators
import scanner_core
import thematic_engine
from ep_ml_engine import engine
import ep_catalyst_enricher

app = Flask(__name__)

DATA_PATH = Path("data/simulations/ep_combined_study_scored.parquet")
DF = None

TOP_SECTORS = [
    "Computer Hardware", "Biotechnology", "Healthcare", "Technology", "Semiconductors",
    "Industrials", "Capital Markets", "Financial Services", "Specialty Industrial Machinery"
]
TOP_THEMES = [
    "Semiconductors", "Biotechnology", "Software - Infrastructure", "Computer Hardware",
    "Bitcoin Miners", "Quantum Computing", "Uranium & Nuclear", "Artificial Intelligence",
    "Communication Equipment", "Solar", "Technology"
]

def get_df():
    global DF
    if DF is None:
        if DATA_PATH.exists():
            print(f"Loading EP multi-quarter dataset from {DATA_PATH}...")
            DF = pd.read_parquet(DATA_PATH)
            DF["theme"] = DF["theme"].fillna("General")
            DF["sector"] = DF["sector"].fillna("Unknown")
            DF["gap_pct"] = DF["gap_pct"].fillna(0.0)
            DF["rvol"] = DF["rvol"].fillna(0.0)
            DF["dvol_m"] = DF["dvol_m"].fillna(0.0)
            DF["close_pos"] = DF["close_pos"].fillna(0.5)
            if "prev_day_gap_pct" in DF.columns:
                DF["prev_day_gap_pct"] = DF["prev_day_gap_pct"].fillna(0.0)
            if "adr_pct" in DF.columns:
                DF["adr_pct"] = DF["adr_pct"].fillna(5.0)
            else:
                DF["adr_pct"] = 5.0
            if "prev_day_gap_pct" in DF.columns:
                DF["prev_day_gap_up"] = DF["prev_day_gap_pct"] > (0.33 * DF["adr_pct"])
            if "is_mechanical_volume_date" not in DF.columns:
                import trading_calendar
                DF = trading_calendar.annotate_calendar_events(DF, date_col="date")
            print(f"Loaded {len(DF)} EP events.")
        else:
            print(f"Error: {DATA_PATH} not found!")
            DF = pd.DataFrame()
    return DF

@app.route("/api/reload_dataset", methods=["GET", "POST"])
def api_reload_dataset():
    global DF
    DF = None
    df = get_df()
    return jsonify({"status": "ok", "rows": len(df), "max_date": str(df["date"].max()) if not df.empty else None})

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Episodic Pivot (EP) Institutional Review & Explorer</title>
<script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #0b0e14; --surface: #151922; --border: #232936;
    --text: #e2e8f0; --muted: #7b849b; --accent: #3b82f6;
    --green: #10b981; --red: #ef4444; --gold: #f59e0b; --purple: #8b5cf6; --cyan: #38bdf8;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
    font-size: 13px; height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 10px 18px; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0;
  }
  .title { font-size: 16px; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 8px; }
  .badge { background: #1e293b; color: var(--gold); border: 1px solid #334155; padding: 2px 7px; border-radius: 4px; font-size: 11px; }

  .handbook-btn {
    background: #1e293b; color: #38bdf8; border: 1px solid #0284c7;
    padding: 6px 14px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease; display: flex; align-items: center; gap: 6px;
  }
  .handbook-btn:hover { background: #0369a1; color: #fff; }

  /* Presets Bar */
  .preset-bar {
    background: #111622; border-bottom: 1px solid var(--border);
    padding: 8px 16px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; flex-shrink: 0;
  }
  .preset-label { font-size: 11px; font-weight: 700; color: var(--gold); text-transform: uppercase; margin-right: 4px; }
  .preset-btn {
    background: #182030; color: #94a3b8; border: 1px solid #2a3449;
    padding: 5px 12px; border-radius: 16px; font-size: 11px; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease;
  }
  .preset-btn:hover { background: #232d42; color: #e2e8f0; border-color: #3b4968; }
  .preset-btn.active {
    background: #2563eb; color: #fff; border-color: #60a5fa; box-shadow: 0 0 10px rgba(37,99,235,0.4);
  }
  .preset-pinnacle {
    background: #082f49; color: #38bdf8; border-color: #0284c7; font-weight: 700;
  }
  .preset-pinnacle.active {
    background: #0284c7; color: #fff; border-color: #38bdf8; box-shadow: 0 0 12px rgba(56,189,248,0.5);
  }

  /* Condition Boosters Bar */
  .booster-bar {
    background: #0c101a; border-bottom: 1px solid var(--border);
    padding: 6px 16px; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; flex-shrink: 0;
  }
  .booster-label { font-size: 11px; font-weight: 700; color: var(--cyan); text-transform: uppercase; margin-right: 4px; }
  .booster-chip {
    background: #151b29; color: #94a3b8; border: 1px solid #242e42;
    padding: 4px 10px; border-radius: 14px; font-size: 11px; font-weight: 600; cursor: pointer;
    display: flex; align-items: center; gap: 6px; transition: all 0.15s ease;
  }
  .booster-chip:hover { background: #1c2538; color: #e2e8f0; border-color: #384666; }
  .booster-chip.active {
    background: rgba(16, 185, 129, 0.15); color: #34d399; border-color: #059669;
  }
  .booster-pill {
    font-size: 10px; font-weight: 700; padding: 1px 5px; border-radius: 4px;
    background: rgba(0,0,0,0.3); color: #fbbf24;
  }
  .booster-reset {
    background: none; border: 1px dashed #475569; color: #94a3b8; padding: 3px 8px;
    border-radius: 12px; font-size: 10px; cursor: pointer; margin-left: 6px;
  }
  .booster-reset:hover { color: #fff; border-color: #94a3b8; }

  /* Toolbar */
  .toolbar {
    background: var(--surface); border-bottom: 1px solid var(--border); padding: 6px 16px;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; flex-shrink: 0;
  }
  .filter-group { display: flex; align-items: center; gap: 6px; }
  .filter-group label { color: var(--muted); font-size: 11px; text-transform: uppercase; font-weight: 600; }
  select, input {
    background: #0f131a; color: #e2e8f0; border: 1px solid var(--border);
    padding: 4px 8px; border-radius: 4px; font-size: 12px; outline: none;
  }
  select:focus, input:focus { border-color: var(--accent); }

  /* Strategy Configuration Bar */
  .strategy-config-bar {
    background: #090d16; border-bottom: 1px solid #1e293b; padding: 7px 16px;
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; font-size: 11.5px;
  }
  .toggle-control {
    display: flex; align-items: center; gap: 6px; cursor: pointer; color: #cbd5e1;
    font-weight: 500; font-size: 11.5px; user-select: none; transition: opacity 0.15s ease;
  }
  .toggle-control:hover { color: #f8fafc; }
  .toggle-control input[type="checkbox"] {
    cursor: pointer; accent-color: #38bdf8; width: 14px; height: 14px; margin: 0;
  }
  .strat-btn {
    background: #1e293b; border: 1px solid #334155; color: #94a3b8; padding: 3px 9px;
    border-radius: 4px; font-size: 11px; cursor: pointer; font-weight: 600; transition: all 0.15s ease;
  }
  .strat-btn:hover { background: #334155; color: #f8fafc; border-color: #64748b; }
  .strat-btn.active-strat { background: #0369a1; border-color: #38bdf8; color: #ffffff; box-shadow: 0 0 8px rgba(56,189,248,0.4); }

  /* KPI Cards */
  .kpi-row {
    display: flex; gap: 12px; padding: 8px 16px; background: #0f131c; border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .kpi-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
    padding: 7px 12px; flex: 1; min-width: 120px; cursor: default;
  }
  .kpi-label { font-size: 11px; color: var(--muted); text-transform: uppercase; font-weight: 600; margin-bottom: 3px; display: flex; align-items: center; justify-content: space-between; }
  .kpi-info-icon { font-size: 10px; color: #475569; cursor: help; }
  .kpi-val { font-size: 16px; font-weight: 700; }
  .kpi-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  /* 3-Pane Workspace */
  .workspace { display: flex; flex: 1; overflow: hidden; }
  
  /* Left Pane: Table */
  .table-pane { flex: 1.0; min-width: 420px; overflow: auto; border-right: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    background: #11151f; color: var(--muted); font-weight: 600; text-align: right;
    padding: 7px 10px; border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10;
    cursor: pointer; user-select: none;
  }
  th.tl { text-align: left; }
  td { padding: 6px 10px; border-bottom: 1px solid #1a202c; text-align: right; white-space: nowrap; }
  td.tl { text-align: left; }
  tr { cursor: pointer; transition: background 0.1s; }
  tr:hover { background: #1a2233; }
  tr.selected { background: #1e293b; outline: 1px solid var(--accent); }

  /* Center Pane: Full-Height Chart */
  .chart-pane { flex: 1.4; min-width: 500px; min-height: 0; display: flex; flex-direction: column; background: #0c0f16; border-right: 1px solid var(--border); position: relative; overflow: hidden; }

  /* Fullscreen Enlarge View: Massive Chart on Left + Info Panel on Right */
  .workspace.fullscreen-chart-mode {
    position: fixed !important;
    inset: 0 !important;
    z-index: 9999 !important;
    width: 100vw !important;
    height: 100vh !important;
    background: #0b0e14 !important;
    overflow: hidden !important;
  }
  .workspace.fullscreen-chart-mode .table-pane {
    display: none !important;
  }
  .workspace.fullscreen-chart-mode .chart-pane {
    flex: 1 !important;
    min-width: 0 !important;
    height: 100vh !important;
    border-right: 1px solid var(--border) !important;
    position: relative !important;
  }
  .workspace.fullscreen-chart-mode .dossier-pane {
    flex: 0 0 440px !important;
    width: 440px !important;
    max-width: 480px !important;
    height: 100vh !important;
    overflow-y: auto !important;
    display: flex !important;
    border-left: 1px solid var(--border) !important;
    box-shadow: -4px 0 20px rgba(0, 0, 0, 0.5) !important;
    z-index: 25 !important;
  }
  .chart-header {
    padding: 8px 16px; background: var(--surface); border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; flex-shrink: 0;
  }
  .chart-sym { font-size: 16px; font-weight: 700; color: #fff; }
  .chart-details { font-size: 12px; color: var(--muted); }
  .btn-chart-enlarge {
    background: #1e293b; color: #38bdf8; border: 1px solid #0284c7;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;
    cursor: pointer; display: inline-flex; align-items: center; gap: 4px;
    transition: all 0.15s ease;
  }
  .btn-chart-enlarge:hover {
    background: #0284c7; color: #fff;
  }
  .btn-chart-enlarge.active {
    background: #0284c7; color: #fff; border-color: #38bdf8;
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.4);
  }

  /* Chart header controls and badges: hidden when minimized so Expand button is unobstructed */
  .chart-enlarged-only-controls {
    display: none !important;
  }
  .workspace.fullscreen-chart-mode .chart-enlarged-only-controls {
    display: flex !important;
    align-items: center;
    gap: 8px;
    flex-wrap: nowrap;
  }
  .workspace.fullscreen-chart-mode #btn_enlarged_stock_list {
    background: #0284c7 !important;
    color: #fff !important;
    border-color: #38bdf8 !important;
    box-shadow: 0 0 10px rgba(56, 189, 248, 0.4);
  }

  /* Chart Settings Floating Panel */
  .chart-settings-panel {
    position: absolute; top: 10px; right: 14px; z-index: 60;
    width: 290px; background: rgba(15, 23, 42, 0.95); border: 1px solid #334155;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.7); border-radius: 8px;
    backdrop-filter: blur(10px); overflow: hidden; display: flex; flex-direction: column;
    animation: fadeIn 0.15s ease-out;
  }
  .settings-panel-header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 8px 12px; background: #111827; border-bottom: 1px solid #1f2937;
  }
  .panel-close-btn {
    background: transparent; border: none; color: #94a3b8; font-size: 16px;
    font-weight: 700; cursor: pointer; line-height: 1; padding: 2px 6px; border-radius: 4px;
  }
  .panel-close-btn:hover { color: #fff; background: #334155; }
  .settings-panel-body {
    padding: 10px 12px; display: flex; flex-direction: column; gap: 10px;
    max-height: 480px; overflow-y: auto;
  }
  .settings-section {
    border-bottom: 1px solid #1e293b; padding-bottom: 8px;
  }
  .settings-section:last-child { border-bottom: none; padding-bottom: 0; }
  .settings-sec-title {
    font-size: 9.5px; font-weight: 800; color: #64748b; letter-spacing: 0.5px;
    margin-bottom: 6px; text-transform: uppercase;
  }
  .settings-row {
    display: flex; align-items: center; margin-bottom: 4px;
  }
  .settings-row:last-child { margin-bottom: 0; }
  
  /* Chart Drawing Toolbar & SVG Canvas */
  .chart-draw-toolbar {
    position: absolute; top: 10px; left: 10px; z-index: 50;
    background: rgba(15, 23, 42, 0.92); border: 1px solid #334155;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.6); border-radius: 6px;
    padding: 3px 6px; display: flex; align-items: center; gap: 4px;
    backdrop-filter: blur(8px);
  }
  .draw-btn {
    background: #1e293b; color: #cbd5e1; border: 1px solid #334155;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 600;
    cursor: pointer; display: inline-flex; align-items: center; gap: 4px;
    transition: all 0.15s ease;
  }
  .draw-btn:hover { background: #334155; color: #fff; }
  .draw-btn.active {
    background: #0284c7; color: #fff; border-color: #38bdf8;
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.5);
  }
  .draw-btn-danger:hover { background: #991b1b; border-color: #ef4444; color: #fff; }

  /* Ticker History Bar */
  .ticker-history-bar {
    background: #0f172a; border-bottom: 2px solid #0284c7;
    padding: 8px 16px; display: flex; align-items: center; gap: 10px; flex-shrink: 0;
    overflow-x: auto; white-space: nowrap; z-index: 5;
  }
  .hist-label { font-size: 11px; font-weight: 700; color: #38bdf8; text-transform: uppercase; letter-spacing: 0.5px; }
  .hist-chips { display: flex; gap: 6px; align-items: center; }
  .hist-chip {
    background: #1e293b; color: #e2e8f0; border: 1px solid #334155;
    padding: 4px 10px; border-radius: 14px; font-size: 11px; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease; display: inline-flex; align-items: center; gap: 6px;
  }
  .hist-chip:hover { background: #0284c7; color: #fff; border-color: #38bdf8; }
  .hist-chip.active {
    background: #0284c7; color: #fff; border-color: #38bdf8; box-shadow: 0 0 10px rgba(56,189,248,0.6);
  }
  .hist-chip-gain { font-size: 10px; font-weight: 700; color: #34d399; }
  #chart-container { flex: 1; min-height: 0; width: 100%; position: relative; overflow: hidden; }

  /* Right Pane: Dedicated Info & Trade Dossier Panel */
  .dossier-pane {
    flex: 1.15; min-width: 380px; max-width: 480px; overflow-y: auto; background: #0e121a;
    display: flex; flex-direction: column; gap: 10px; padding: 12px 14px;
  }

  /* Right Pane Cards */
  .panel-card {
    background: #131824; border: 1px solid #232d42; border-radius: 6px; padding: 10px 12px;
    display: flex; flex-direction: column; gap: 8px;
  }
  .panel-card-title {
    font-size: 11px; font-weight: 700; color: var(--gold); text-transform: uppercase; letter-spacing: 0.5px;
    display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #1f2738; padding-bottom: 5px;
  }

  /* Strategy Portfolio Stats */
  .portfolio-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .port-box {
    background: #0d121c; border: 1px solid #1c2538; border-radius: 4px; padding: 6px 8px;
    display: flex; flex-direction: column; gap: 2px;
  }
  .port-lbl { font-size: 9px; color: var(--muted); text-transform: uppercase; font-weight: 700; }
  .port-val { font-size: 13px; font-weight: 700; color: #fff; }
  .port-sub { font-size: 10px; color: var(--muted); }

  /* Sector/Theme Context */
  .ctx-row { display: flex; flex-direction: column; gap: 6px; font-size: 12px; }
  .ctx-item { display: flex; justify-content: space-between; align-items: center; }
  .ctx-tag { font-weight: 600; color: #f1f5f9; }
  .ctx-pctiles { display: flex; gap: 4px; }
  .pctile-badge { font-size: 10px; font-weight: 700; padding: 2px 6px; border-radius: 3px; }
  .pctile-high { background: rgba(16, 185, 129, 0.2); color: #34d399; }
  .pctile-mid { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
  .pctile-low { background: rgba(239, 68, 68, 0.2); color: #f87171; }
  .diag-pill {
    padding: 4px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; line-height: 1.4;
  }
  .diag-tailwind { background: rgba(16, 185, 129, 0.12); color: #34d399; border-left: 3px solid #10b981; }
  .diag-neutral { background: rgba(148, 163, 184, 0.12); color: #cbd5e1; border-left: 3px solid #64748b; }
  .diag-drag { background: rgba(239, 68, 68, 0.12); color: #f87171; border-left: 3px solid #ef4444; }

  /* Stepper */
  .stepper-list { display: flex; flex-direction: column; gap: 6px; }
  .step-row {
    background: #0c101a; border: 1px solid #1c2436; border-radius: 4px; padding: 6px 10px;
    display: flex; flex-direction: column; gap: 2px;
  }
  .step-top { display: flex; justify-content: space-between; align-items: center; }
  .step-title { font-size: 10px; color: var(--muted); text-transform: uppercase; font-weight: 600; }
  .step-badge { font-size: 11px; font-weight: 700; }
  .step-sub { font-size: 11px; color: #94a3b8; }

  /* Trade Plan & Outcome */
  .trade-plan-grid { display: flex; flex-direction: column; gap: 6px; }
  .tp-row { display: flex; justify-content: space-between; align-items: center; font-size: 11px; }
  .tp-lbl { color: var(--muted); }
  .tp-val { font-weight: 700; color: #fff; }

  /* Tags */
  .tag { padding: 2px 6px; border-radius: 4px; font-size: 11px; font-weight: 600; display: inline-block; }
  .tag-runaway { background: rgba(16, 185, 129, 0.2); color: #34d399; }
  .tag-digestion { background: rgba(59, 130, 246, 0.2); color: #60a5fa; }
  .tag-fade { background: rgba(148, 163, 184, 0.2); color: #94a3b8; }
  .tag-trap { background: rgba(239, 68, 68, 0.2); color: #f87171; }
  .tag-held { color: #34d399; }
  .tag-violated { color: #f87171; }

  /* Modal */
  .modal-overlay {
    display: none; position: fixed; inset: 0; background: rgba(0, 0, 0, 0.8);
    z-index: 100005 !important; justify-content: center; align-items: center; padding: 20px;
    backdrop-filter: blur(4px);
  }
  .modal-overlay.active { display: flex; }

  /* Enlarged Stock List Table */
  .esl-table { width: 100%; border-collapse: collapse; font-size: 11.5px; }
  .esl-table th {
    padding: 7px 10px; background: #161e2e; color: #94a3b8; font-weight: 700;
    text-transform: uppercase; font-size: 10px; letter-spacing: 0.5px;
    border-bottom: 1px solid #283548; user-select: none;
  }
  .esl-table th.tl { text-align: left; }
  .esl-table td { padding: 6px 10px; border-bottom: 1px solid #1a2333; }
  .esl-table td.tl { text-align: left; }
  .esl-table tr { cursor: pointer; transition: background 0.12s ease; }
  .esl-table tr:hover { background: rgba(56, 189, 248, 0.08); }
  .esl-table tr.selected { background: rgba(2, 132, 199, 0.22) !important; border-left: 3px solid #38bdf8; }
  .modal-box {
    background: #121722; border: 1px solid #2d3748; border-radius: 8px; width: 100%; max-width: 900px;
    max-height: 85vh; display: flex; flex-direction: column; box-shadow: 0 10px 30px rgba(0,0,0,0.8);
  }
  .modal-header {
    padding: 14px 20px; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; background: #171d2b;
  }
  .modal-title { font-size: 15px; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 8px; }
  .modal-close {
    background: none; border: none; color: var(--muted); font-size: 20px; cursor: pointer;
  }
  .modal-close:hover { color: #fff; }
  .modal-body {
    padding: 18px 22px; overflow-y: auto; line-height: 1.6; font-size: 12px; color: #cbd5e1;
    display: flex; flex-direction: column; gap: 14px;
  }
  .modal-h2 { font-size: 13px; font-weight: 700; color: var(--gold); margin-top: 4px; border-bottom: 1px solid #232d42; padding-bottom: 4px; }
  .hb-list { list-style: disc; margin-left: 20px; }
  .hb-list li { margin-bottom: 6px; }
  .hb-quote { background: #1a2233; border-left: 3px solid var(--accent); padding: 8px 12px; border-radius: 4px; font-style: italic; }
  .hb-table { width: 100%; border-collapse: collapse; margin: 6px 0 10px 0; font-size: 11px; }
  .hb-table th { background: #172033; color: #f8fafc; padding: 7px 10px; text-align: left; border: 1px solid #28354d; font-weight: 700; }
  .hb-table td { padding: 7px 10px; border: 1px solid #1c2538; vertical-align: top; }
  .hb-table tr:nth-child(even) { background: #0c121e; }
  .hb-table tr:hover { background: #151e30; }
  .hb-sub { font-size: 10px; color: var(--muted); }
  .hb-pill { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 10px; font-weight: 700; }
  .hb-pill-green { background: rgba(16, 185, 129, 0.2); color: #34d399; }
  .hb-pill-blue { background: rgba(59, 130, 246, 0.2); color: #60a5fa; }
  .hb-pill-gold { background: rgba(245, 158, 11, 0.2); color: #fbbf24; }
  .hb-pill-purple { background: rgba(168, 85, 247, 0.2); color: #c084fc; }
</style>
</head>
<body>

<header>
  <div class="title">
    <span>⚡ Episodic Pivot (EP) Institutional Review</span>
    <span class="badge">Multi-Quarter PEAD Study (10 Years · 2016–2026)</span>
  </div>
  <div style="display:flex; align-items:center; gap:12px;">
    <div style="font-size:12px; color:var(--muted);">
      3-Pane Workspace · Trade 1 + Trade 2 Yellow Re-Entry · Portfolio EV &amp; Drawdown
    </div>
    <a href="/api/download_handbook" target="_blank" class="handbook-btn" style="background:#065f46; border-color:#059669; color:#34d399; text-decoration:none;">📄 Download PDF Report</a>
    <button class="handbook-btn" onclick="openHandbook()">📘 Playbook Handbook &amp; Rules</button>
  </div>
</header>

<div class="preset-bar">
  <span class="preset-label">💡 Playbook Insights:</span>
  <button class="preset-btn" onclick="setPreset('all')">All Events (10-Yr)</button>
  <button class="preset-btn preset-pinnacle active" onclick="setPreset('pinnacle')">💎 Pinnacle Elite (Best Quality Only)</button>
  <button class="preset-btn" onclick="setPreset('emerging')" style="border-color:#8b5cf6; color:#c4b5fd;">🌟 Emerging Leaders (Velocity &amp; Power)</button>
  <button class="preset-btn" onclick="setPreset('sweet_spot')">⭐ Institutional Sweet Spot</button>
  <button class="preset-btn" onclick="setPreset('compounders')">🚀 Multi-Quarter Leaders</button>
  <button class="preset-btn" onclick="setPreset('sweet_spot_failures')" style="border-color:#ef4444; color:#fca5a5;">❌ Sweet Spot Failures</button>
  <button class="preset-btn" onclick="setPreset('traps')">⚠️ Toxic Gap &amp; Crap Traps</button>
  <button class="preset-btn" onclick="setPreset('turnaround')">🔄 Neglected Turnarounds</button>
  <button class="preset-btn" onclick="setPreset('high_beta')">⚡ High-Beta Momentum</button>
  <button class="preset-btn" onclick="setPreset('idiosyncratic')" style="border-color:#10b981; color:#6ee7b7;">🎯 Idiosyncratic Alpha (Headwind Override)</button>
  <button class="preset-btn" onclick="setPreset('conservative')" style="border-color:#38bdf8; color:#38bdf8;">🛡️ Conservative Swing (Delayed Breakout)</button>
</div>

<div class="booster-bar">
  <span class="booster-label">⚡ Expectancy Boosters:</span>
  <div class="booster-chip" id="b_veto_headwind" onclick="toggleBooster('veto_headwind')" title="Hard Veto: Filters out any setups occurring in sectors or themes stuck in the bottom 35th percentile (severe multi-month headwind). Cuts trap rate from 38% to 15%.">
    <span>🚫 Veto Severe Headwinds</span>
    <span class="booster-pill">Trap -23%</span>
  </div>
  <div class="booster-chip" id="b_win_sectors" onclick="toggleBooster('win_sectors')" title="Filters exclusively to historically winning sectors/themes (Computer Hardware, Biotech, Tech, Healthcare, Industrials, Capital Markets) where expectancy is >= +1.0 R">
    <span>🏆 Winning Sectors Only</span>
    <span class="booster-pill">+1.35 R Exp</span>
  </div>
  <div class="booster-chip" id="b_tailwind" onclick="toggleBooster('tailwind')" title="Requires stock to have Sector or Theme momentum >= 60th percentile at time of EP">
    <span>🟢 Momentum Tailwind (≥60th)</span>
    <span class="booster-pill">+0.61 R Exp</span>
  </div>
  <div class="booster-chip" id="b_48h" onclick="toggleBooster('48h')" title="Requires holding the upper 50% of Day 1 candle body by Day 3. Cuts trap rate from 48% down to 26%">
    <span>🛡️ 48H Upper Body Absorption</span>
    <span class="booster-pill">Trap -22%</span>
  </div>
  <div class="booster-chip" id="b_elite_close" onclick="toggleBooster('elite_close')" title="Requires Day 1 close in the top 20% of the daily high-low range (ClosePos >= 0.80)">
    <span>⭐ Elite ClosePos (≥0.80)</span>
    <span class="booster-pill">+0.69 R Exp</span>
  </div>
  <div class="booster-chip" id="b_held_5d" onclick="toggleBooster('held_5d')" title="Filters to events where Day 1 Low was cleanly respected across all 5 initial sessions">
    <span>🔥 5D Support (Held D1 Low)</span>
    <span class="booster-pill">+1.76 R Exp</span>
  </div>
  <div class="booster-chip" id="b_no_prev_gap" onclick="toggleBooster('no_prev_gap')" title="Filters out EPs that already gapped up on Day -1 by > 0.33×ADR before the catalyst">
    <span>🛡️ Clean Pivot (No Gap &gt; 0.33×ADR)</span>
    <span class="booster-pill">Trap Avoidance</span>
  </div>
  <div class="booster-chip active" id="b_rs90" onclick="toggleBooster('rs90')" title="Requires stock to have Relative Strength (RS) score >= 90 combined with Stage 2 Bullish stack or within 15% of 52-week highs. Avoids bottom-fisher rebound traps.">
    <span>🏆 RS ≥ 90 (Stage 2 / ≤15% 52W)</span>
    <span class="booster-pill">+0.31 R Exp</span>
  </div>
  <button class="booster-reset" onclick="resetBoosters()">Clear Boosters</button>
</div>

<div class="toolbar">
  <div class="filter-group">
    <label title="Filter by structural post-pivot outcome">Outcome</label>
    <select id="f_outcome">
      <option value="">All Outcomes</option>
      <option value="Runaway Monster">🚀 Runaway Monster (+30% to +300%)</option>
      <option value="Digestion & 2nd Break">📈 Digestion & 2nd Break</option>
      <option value="Fade to Black / Churn">🌫 Fade / Churn</option>
      <option value="Gap & Crap Trap">⚠️ Gap & Crap Trap</option>
    </select>
  </div>

  <div class="filter-group">
    <label title="Filter by peak gain milestone achieved">Milestone / Gain</label>
    <select id="f_milestone">
      <option value="">Any Milestone</option>
      <option value="tier_30_75">🎯 Solid Move (+30% to +75%)</option>
      <option value="tier_80_150">🚀 Major Runner (+80% to +150%)</option>
      <option value="tier_200_plus">🔥 Monster Compounding (+200%+)</option>
      <option value="30">+30% Significant Move</option>
      <option value="50">+50% Peak Gain</option>
      <option value="100">💰 +100% Doubler</option>
      <option value="200">🔥 +200% Triple</option>
      <option value="300">💎 +300% 4-Bagger</option>
    </select>
  </div>

  <div class="filter-group">
    <label>Sector</label>
    <select id="f_sector"><option value="">All Sectors</option></select>
  </div>

  <div class="filter-group">
    <label>Theme</label>
    <select id="f_theme"><option value="">All Themes</option></select>
  </div>

  <div class="filter-group">
    <label title="Day 3 (48h mark): Did price hold the upper 50% of Day 1's candle body?">48H Retrace</label>
    <select id="f_retrace">
      <option value="">All</option>
      <option value="held">✓ Held (Absorbed)</option>
      <option value="violated">✗ Violated (&gt;50% Lost)</option>
    </select>
  </div>

  <div class="filter-group">
    <label title="Position of Day 1 close within the day's high-low range (1.0 = High of Day)">Close Pos</label>
    <select id="f_cpos">
      <option value="">All</option>
      <option value="elite">Elite (&ge; 0.85)</option>
      <option value="strong">Strong (0.65 - 0.85)</option>
      <option value="weak">Weak (&lt; 0.65)</option>
    </select>
  </div>

  <div class="filter-group">
    <label>Subtype</label>
    <select id="f_subtype">
      <option value="">All Subtypes</option>
      <option value="classic">Classic Catalyst Gap (&ge;6%)</option>
      <option value="bigmove">Big Move Intraday Surge</option>
      <option value="ep9m">EP-9M (9M+ Shares)</option>
      <option value="dre">DRE (Delayed Reaction EP)</option>
    </select>
  </div>

  <div class="filter-group">
    <label>Symbol Search</label>
    <input type="text" id="f_search" placeholder="e.g. BOOT" style="background:#11151f; border:1px solid #232d42; color:#fff; padding:4px 8px; border-radius:4px; font-size:11px; width:90px; text-transform:uppercase;">
  </div>

  <div class="filter-group">
    <label>Year</label>
    <select id="f_year"><option value="">All Years</option></select>
  </div>

  <div class="filter-group">
    <label title="Filter to EPs that occurred within the recent N days">Recent</label>
    <select id="f_recent_days" style="color:#38bdf8; font-weight:700;">
      <option value="">All History (10 Yrs)</option>
      <option value="5">Recent 5 Days (Past Wk)</option>
      <option value="10">Recent 10 Days (2 Wks)</option>
      <option value="20">Recent 20 Days (~1 Mo)</option>
      <option value="30">Recent 30 Days</option>
      <option value="45">Recent 45 Days (~6 Wk)</option>
      <option value="60">Recent 60 Days (Quarter)</option>
      <option value="90">Recent 90 Days</option>
      <option value="180">Recent 180 Days (Half-Year)</option>
      <option value="365">Recent 365 Days (1 Year)</option>
      <option value="custom">Custom N Days...</option>
    </select>
    <input type="number" id="f_recent_days_custom" placeholder="N days" min="1" max="3650" style="display:none; width:65px; background:#11151f; border:1px solid #0284c7; color:#38bdf8; padding:3px 6px; border-radius:4px; font-size:11px; font-weight:700;">
  </div>

  <div class="filter-group">
    <label title="Filter by V2 Machine Learning Conviction Probability P(+50%)">V2 Score</label>
    <select id="f_v2" style="color:var(--green); font-weight:700;">
      <option value="">All V2 Scores</option>
      <option value="20">⚡ &ge; 20% (Pyramid Qualified)</option>
      <option value="30">🔥 &ge; 30% (High Conviction)</option>
      <option value="40">🏆 &ge; 40% (Elite Conviction)</option>
      <option value="50">💎 &ge; 50% (Ultra Conviction)</option>
      <option value="sub20">⚠️ &lt; 20% (Unqualified)</option>
    </select>
  </div>

  <div class="filter-group">
    <label title="Filter out EPs that gapped up on Day -1 by > 0.33×ADR before catalyst">Prior Day Gap</label>
    <select id="f_prev_gap">
      <option value="">All</option>
      <option value="no_gap">🛡️ Clean (No Gap &gt; 0.33×ADR)</option>
      <option value="gap_up">⚠️ Prior Gap Up (&gt; 0.33×ADR)</option>
    </select>
  </div>

  <div class="filter-group">
    <label title="Filter out mechanical volume spikes (Quad Witching, Monthly OpEx, Russell Reconstitution, Month/Quarter-End)">Calendar</label>
    <select id="f_calendar">
      <option value="">All Dates</option>
      <option value="clean">🛡️ Clean (Exclude Special Volume Dates)</option>
      <option value="opex">⚠️ Monthly OpEx</option>
      <option value="quad">⚠️ Quad Witching</option>
      <option value="russell">⚠️ Russell Reconstitution</option>
      <option value="month_end">⚠️ Month / Quarter-End</option>
    </select>
  </div>

  <div class="filter-group">
    <label title="Filter by Institutional Relative Strength (RS) rating (1-99) &amp; structural posture">RS Score</label>
    <select id="f_rs" style="color:var(--green); font-weight:700;">
      <option value="">All RS Scores</option>
      <option value="rs90_posture" selected>🏆 RS ≥ 90 (Stage 2 / ≤15% 52W)</option>
      <option value="rs80_posture">⭐ RS ≥ 80 (Stage 2 / ≤15% 52W)</option>
      <option value="rs90">🔥 RS ≥ 90 (All)</option>
      <option value="rs80">📈 RS ≥ 80 (All)</option>
      <option value="rs70">📊 RS ≥ 70 (All)</option>
      <option value="stage2">🟢 Stage 2 Bullish Only</option>
      <option value="hi15">🎯 Within 15% 52W High Only</option>
      <option value="sub70">⚠️ RS &lt; 70 (Lagging / Traps)</option>
    </select>
  </div>

</div>

<div class="strategy-config-bar">
  <div style="display:flex; align-items:center; gap:8px;">
    <span style="font-weight:700; color:#f8fafc; font-size:12px; display:flex; align-items:center; gap:5px;">
      ⚙️ Strategy Rules:
    </span>
    <span style="color:#38bdf8; font-size:11px; font-weight:700; background:#0c2340; border:1px solid #0284c7; padding:2px 8px; border-radius:10px;" id="strategy_mode_badge">AI-Enhanced Optimal</span>
  </div>
  
  <div style="display:flex; align-items:center; gap:14px; flex-wrap:wrap;">
    <!-- Selector: Trade 1 Entry Mode -->
    <div style="display:flex; align-items:center; gap:6px; background:#0f172a; padding:3px 8px; border-radius:6px; border:1px solid #1e293b;">
      <label style="color:#94a3b8; font-size:11px; font-weight:700; text-transform:uppercase;">T1 Mode:</label>
      <select id="cfg_t1_mode" onchange="onStrategyConfigChange()" style="background:#1e293b; color:#38bdf8; border:1px solid #0284c7; padding:2px 6px; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;">
        <option value="delayed" selected>⚡ Delayed Breakout (Zero-Lookahead: 48H Confirmed + V2 ML)</option>
      </select>
    </div>

    <!-- Toggle 0: Trade 1 Entry -->
    <label class="toggle-control" title="When ON: executes Trade 1. When OFF: skips Trade 1 entirely and only trades continuation legs (Trade 2 & 3).">
      <input type="checkbox" id="cfg_trade1" checked onchange="onStrategyConfigChange()">
      <span class="toggle-label">🚀 Trade 1 Entry</span>
    </label>

    <!-- Toggle 1: V2 Pyramiding -->
    <label class="toggle-control" id="cfg_pyramid_container" title="When ON: adds +50% position size on Day 5 when V2 conviction holds (prob_50 >= 0.20), boosting EV from +1.13R to +1.50R.">
      <input type="checkbox" id="cfg_pyramid" checked onchange="onStrategyConfigChange()">
      <span class="toggle-label">📈 V2 Pyramiding (+50%)</span>
    </label>

    <!-- Toggle 2: ML Climax Exit -->
    <label class="toggle-control" id="cfg_ml_climax_container" title="When ON: exits trade on momentum exhaustion when ML Exhaustion probability > 0.80. When OFF: rides the 50 SMA baseline.">
      <input type="checkbox" id="cfg_ml_climax" checked onchange="onStrategyConfigChange()">
      <span class="toggle-label">🎯 ML Climax Exit</span>
    </label>

    <!-- Toggle 3: ML Trailing Stop -->
    <label class="toggle-control" id="cfg_ml_stop_container" title="When ON: dynamically trails stop based on 30th percentile MAE model to limit losses. When OFF: fixed stop.">
      <input type="checkbox" id="cfg_ml_stop" checked onchange="onStrategyConfigChange()">
      <span class="toggle-label">🛑 ML Trailing Stop</span>
    </label>

    <!-- Config: Climax Partial Profit % -->
    <div id="cfg_climax_pct_container" style="display:flex; align-items:center; gap:5px; background:#0f172a; padding:2px 7px; border-radius:6px; border:1px solid #1e293b;" title="Partial profit percentage to lock in when ML Climax triggers">
      <label style="color:#94a3b8; font-size:11px; font-weight:700;">🎯 Climax %:</label>
      <select id="cfg_climax_pct" onchange="onStrategyConfigChange()" style="background:#1e293b; color:var(--gold); border:1px solid #f59e0b; padding:2px 4px; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;">
        <option value="0.25">25%</option>
        <option value="0.33">33%</option>
        <option value="0.50" selected>50%</option>
        <option value="0.66">66%</option>
        <option value="0.75">75%</option>
      </select>
    </div>

    <!-- Config: Climax & Trailer R-Hurdle -->
    <div id="cfg_climax_hurdle_container" style="display:flex; align-items:center; gap:5px; background:#0f172a; padding:2px 7px; border-radius:6px; border:1px solid #1e293b;" title="Exhaustion &amp; Trailing activation hurdle (minimum unrealized R required)">
      <label style="color:#94a3b8; font-size:11px; font-weight:700;">⚡ Exhaustion / Hurdle:</label>
      <select id="cfg_climax_hurdle" onchange="onStrategyConfigChange()" style="background:#1e293b; color:var(--cyan); border:1px solid #0284c7; padding:2px 4px; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;">
        <option value="2.0">2.0 R</option>
        <option value="3.0" selected>3.0 R</option>
        <option value="4.0">4.0 R</option>
        <option value="5.0">5.0 R</option>
      </select>
    </div>

    <!-- Toggle 4: Multi-Leg (Trade 2 & 3) -->
    <label class="toggle-control" title="When ON: monitors for Dual-Window continuation setups (Track A HTF Days 3–25 + Track B Base Ribbon Days 10–65), compounding multi-leg R.">
      <input type="checkbox" id="cfg_multileg" checked onchange="onStrategyConfigChange()">
      <span class="toggle-label">♻️ Multi-Leg (Trade 2 &amp; 3)</span>
    </label>

    <!-- Toggle 5: AI Conviction Filter -->
    <label class="toggle-control" id="cfg_multileg_ml_container" title="When ON: enforces V2 Conviction (prob_50 >= 0.20 on delayed entry) and Re-Entry ML models (prob >= 0.35 on continuations). When OFF: takes all mechanical technical setups.">
      <input type="checkbox" id="cfg_multileg_ml" checked onchange="onStrategyConfigChange()">
      <span class="toggle-label">🤖 AI Conviction Filter</span>
    </label>

    <!-- Quick Presets -->
    <div style="display:flex; gap:6px; flex-wrap:wrap;">
      <button class="strat-btn active-strat" id="btn_strat_optimal" onclick="setStrategyPreset('ai_optimal')" title="All ML features ON: Delayed Breakout, Day 5 Pyramiding, and ML Continuations (+0.82R EV, +1,074.8R P&L)">⚡ AI-Optimal (1+2+3)</button>
      <button class="strat-btn" id="btn_strat_t1_pyramid" onclick="setStrategyPreset('t1_pyramid')" title="Trade 1 Delayed Breakout + Day 5 Pyramiding: Apex Alpha & Low Drawdown (+1.51R EV, 2.99 PF, -25.9R Max DD)">🔥 T1 Delayed + Pyramid</button>
      <button class="strat-btn" id="btn_strat_t1_delayed" onclick="setStrategyPreset('t1_delayed')" title="Trade 1 Delayed Breakout Standard (1.0x Size): Lowest Drawdown (+1.14R EV, 2.98 PF, -16.9R Max DD)">🛡️ T1 Delayed Std</button>
      <button class="strat-btn" id="btn_strat_t23" onclick="setStrategyPreset('t23_only')" title="Trade 2 & 3 only: Skip Day 1 gap risk entirely, enter only on subsequent continuation legs (+0.44R EV, +377.6R P&L)">♻️ Trade 2 &amp; 3 Only</button>
    </div>
  </div>
</div>

<div class="kpi-row">
  <div class="kpi-card" title="Total count of historical EP events meeting the active filter criteria">
    <div class="kpi-label">Strategy Trades <span class="kpi-info-icon">ℹ</span></div>
    <div class="kpi-val" id="kpi_count">747</div>
    <div class="kpi-sub" id="kpi_pct">Pinnacle Elite · 11.5% of Study</div>
  </div>
  <div class="kpi-card" title="Expected Value (EV) per trade across the complete multi-leg system (Trade 1 Base + Trade 2/3 Yellow Re-entries with progressive exposure)">
    <div class="kpi-label">Strategy EV (Expectancy) <span class="kpi-info-icon">ℹ</span></div>
    <div class="kpi-val" style="color:var(--green);" id="kpi_expectancy">+0.00 R</div>
    <div class="kpi-sub" id="kpi_ev_sub">Per Trade · ML Dynamic Stop (Alpha=0.50)</div>
  </div>
  <div class="kpi-card" title="Cumulative portfolio P&L in R-multiples across all filtered trades">
    <div class="kpi-label">Total Strategy P&L <span class="kpi-info-icon">ℹ</span></div>
    <div class="kpi-val" style="color:var(--gold);" id="kpi_pnl">+223.21 R</div>
    <div class="kpi-sub" id="kpi_pnl_sub">ML Peak Exhaustion</div>
  </div>
  <div class="kpi-card" title="Trade Execution Win Rate: Percentage of trades with positive R-multiples upon trade exit (incorporating stop losses & scratches) vs raw 60-day unstopped market drift">
    <div class="kpi-label">Trade Win Rate <span class="kpi-info-icon">ℹ</span></div>
    <div class="kpi-val" style="color:var(--accent);" id="kpi_winrate">38.9%</div>
    <div class="kpi-sub" id="kpi_winrate_sub">Avg Win: +9.8R · Avg Loss: -0.7R</div>
  </div>
  <div class="kpi-card" title="Maximum peak-to-trough portfolio drawdown in R-multiples and profit factor (gross profits divided by gross losses)">
    <div class="kpi-label">Max Drawdown &amp; Profit Factor <span class="kpi-info-icon">ℹ</span></div>
    <div class="kpi-val" style="color:var(--cyan);" id="kpi_dd_pf">-8.00 R</div>
    <div class="kpi-sub" id="kpi_dd_sub">Profit Factor: 10.54</div>
  </div>
</div>

<div class="workspace">
  <!-- 1. Left Pane: Table -->
  <div class="table-pane">
    <table id="events-table">
      <thead>
        <tr>
          <th class="tl" onclick="sortBy('date')" title="Date of EP event">Date</th>
          <th class="tl" onclick="sortBy('symbol')" title="Stock ticker">Symbol</th>
          <th class="tl" onclick="sortBy('sector')" title="Finviz sector">Sector</th>
          <th class="tl" onclick="sortBy('theme')" title="Deterministic theme cluster">Theme</th>
          <th onclick="sortBy('gap_pct')" title="Overnight gap %">Gap %</th>
          <th onclick="sortBy('rvol')" title="Day 1 relative volume vs 50D avg">RVOL</th>
          <th onclick="sortBy('close_pos')" title="Close position in daily range (0 to 1)">ClosePos</th>
          <th class="tl" onclick="sortBy('violated_48h')" title="48H absorption status">48H</th>
          <th onclick="sortBy('ret_20d')" title="20-day return %">20D %</th>
          <th onclick="sortBy('ret_60d')" title="60-day return %">60D %</th>
          <th onclick="sortBy('max_gain')" title="Peak favorable excursion within 180 days">Max Gain %</th>
          <th onclick="sortBy('strat_r')" title="Active Strategy Return and R-Multiple for Selected Mode">Strategy R</th>
          <th class="tl" onclick="sortBy('outcome')" title="Structural classification">Outcome</th>
          <th onclick="sortBy('ml_50')" title="AI Probability for +50% target">AI 50</th>
          <th onclick="sortBy('ml_150')" title="AI Probability for +150% target">AI 150</th>
        </tr>
      </thead>
      <tbody id="table-body">
        <tr><td colspan="15" style="text-align:center; padding:30px; color:var(--muted);">Loading events...</td></tr>
      </tbody>
    </table>
  </div>

  <!-- 2. Center Pane: Interactive Chart (Full Height) -->
  <div class="chart-pane">
    <div class="chart-header">
      <div style="min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; padding-right:8px;">
        <span class="chart-sym" id="chart_sym">Select an event</span>
        <span class="chart-details" id="chart_sub" style="margin-left:6px;">Click any row on the left to inspect chart &amp; dossier</span>
      </div>
      <div style="display:flex; align-items:center; gap:8px; flex-shrink:0;">
        <div class="chart-enlarged-only-controls">
          <!-- Hidden inputs for programmatic compatibility -->
          <input type="checkbox" id="chk_ema10" checked style="display:none;" onchange="toggleEma10()">
          <input type="checkbox" id="chk_ema20" checked style="display:none;" onchange="toggleEma20()">
          <input type="checkbox" id="chk_sma50" checked style="display:none;" onchange="toggleSma50()">
          <input type="checkbox" id="chk_larsson" checked style="display:none;" onchange="toggleLarsson()">

          <div id="lbl_hover_adr" style="display:inline-flex; align-items:center; gap:4px; background:rgba(56,189,248,0.12); border:1px solid #0284c7; padding:2px 8px; border-radius:4px; font-size:11px;" title="ADR(14) 14-Day Average Daily Range on Hover">
            <span style="color:#38bdf8; font-weight:700;">📊 ADR(14):</span>
            <span id="val_hover_adr" style="color:#38bdf8; font-weight:700;">—</span>
          </div>

          <div id="lbl_hover_exhaustion" style="display:inline-flex; align-items:center; gap:5px; background:rgba(244,63,94,0.12); border:1px solid #f43f5e; padding:2px 8px; border-radius:4px; font-size:11px;" title="ML Climax Exhaustion Probability &amp; Level on Hover">
            <span style="color:#f43f5e; font-weight:700;">🔥 Exhaustion:</span>
            <span id="val_hover_exhaustion" style="color:#f43f5e; font-weight:700;">—</span>
          </div>

          <div id="chart_tags"></div>
          <button id="btn_chart_settings" class="btn-chart-enlarge" onclick="toggleChartSettings()" title="Configure Chart Displays, Markers, and Parameters">⚙️ Settings</button>
          <button id="btn_toggle_draw" class="btn-chart-enlarge" onclick="toggleDrawToolbar()" title="Toggle on-chart drawing tools (Measure, Line, Text, Arrow)">✏️ Tools</button>
          <button id="btn_enlarged_stock_list" class="btn-chart-enlarge" onclick="openEnlargedStockListModal()" title="Open filtered stock list to select another ticker">
            📋 Stocks (<span id="lbl_enlarged_stock_count">0</span>)
          </button>
          <div style="display:inline-flex; align-items:center; gap:2px;">
            <button id="btn_chart_prev_ticker" class="btn-chart-enlarge" onclick="stepFilteredStock(-1)" title="Previous ticker in filtered list (Arrow Left)" style="padding:3px 6px;">◀</button>
            <button id="btn_chart_next_ticker" class="btn-chart-enlarge" onclick="stepFilteredStock(1)" title="Next ticker in filtered list (Arrow Right)" style="padding:3px 6px;">▶</button>
          </div>
        </div>
        <button id="btn_chart_fullscreen" class="btn-chart-enlarge btn-chart-expand-main" onclick="toggleChartFullscreen()" title="Toggle full-screen chart display (Esc to exit)" style="flex-shrink:0;">⛶ Enlarge</button>
      </div>
    </div>
    <div class="ticker-history-bar" id="ticker_history_bar" style="display:none;">
      <span class="hist-label">📅 Historical EPs for <b id="hist_ticker_name">SYM</b> (<span id="hist_count">0</span>):</span>
      <div class="hist-chips" id="hist_chips"></div>
    </div>
    <div id="chart-container">
      <!-- Floating Hover HUD Badge on Chart Canvas -->
      <div id="chart_hover_hud" style="display:none; position:absolute; top:12px; left:12px; z-index:45; background:rgba(15,23,42,0.92); backdrop-filter:blur(8px); border:1px solid #334155; border-radius:6px; padding:4px 10px; font-size:11px; color:#e2e8f0; pointer-events:none; box-shadow:0 4px 14px rgba(0,0,0,0.6);">
        <span id="hud_date" style="color:#94a3b8; font-weight:600; margin-right:8px;">—</span>
        <span id="hud_adr" style="color:#38bdf8; font-weight:700; margin-right:8px;">📊 ADR(14): —</span>
        <span id="hud_exhaustion" style="color:#f43f5e; font-weight:700;">🔥 Exhaustion: —</span>
        <span id="hud_ep_reason" style="display:none; margin-left:8px; padding-left:8px; border-left:1px solid #334155;"></span>
      </div>

      <!-- Floating Chart & Marker Settings Panel -->
      <div id="chart_settings_panel" class="chart-settings-panel" style="display:none;">
        <div class="settings-panel-header">
          <span style="font-weight:700; color:#f8fafc; font-size:12px; display:flex; align-items:center; gap:6px;">
            <span>⚙️</span> Chart &amp; Marker Settings
          </span>
          <button type="button" class="panel-close-btn" onclick="toggleChartSettings()" title="Close Settings">&times;</button>
        </div>
        <div class="settings-panel-body">
          <div class="settings-section">
            <div class="settings-sec-title">📈 MOVING AVERAGES &amp; RIBBONS</div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;">
                <input type="checkbox" id="chk_settings_ema10" checked onchange="syncSettingCheckbox('chk_ema10', this.checked); toggleEma10()">
                <span class="toggle-label" style="color:#f97316;">10 EMA (Momentum)</span>
              </label>
            </div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;">
                <input type="checkbox" id="chk_settings_ema20" checked onchange="syncSettingCheckbox('chk_ema20', this.checked); toggleEma20()">
                <span class="toggle-label" style="color:#3b82f6;">20 EMA (Swing baseline)</span>
              </label>
            </div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;">
                <input type="checkbox" id="chk_settings_sma50" checked onchange="syncSettingCheckbox('chk_sma50', this.checked); toggleSma50()">
                <span class="toggle-label" style="color:#8b5cf6;">50 SMA (Institutional trend)</span>
              </label>
            </div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;">
                <input type="checkbox" id="chk_settings_vol_ma20" checked onchange="toggleVolMa20()">
                <span class="toggle-label" style="color:#38bdf8;">20 Day Volume MA</span>
              </label>
            </div>
            <div class="settings-row" style="margin-top:2px;">
              <label class="toggle-control" style="margin:0; font-size:11px;">
                <input type="checkbox" id="chk_settings_larsson" checked onchange="syncSettingCheckbox('chk_larsson', this.checked); toggleLarsson()">
                <span class="toggle-label" style="color:#eab308; font-weight:700;">Larsson Line Ribbon</span>
              </label>
            </div>
            <div class="settings-row" style="margin-top:6px; justify-content:space-between; align-items:center; background:#111827; padding:4px 8px; border-radius:4px; border:1px solid #1f2937;">
              <div style="display:flex; align-items:center; gap:6px;">
                <span style="font-size:11px; color:#cbd5e1; font-weight:600;">Fastest EMA:</span>
                <input type="number" id="cfg_larsson_fastest" value="32" min="3" max="80" style="width:42px; background:#1e293b; color:#38bdf8; border:1px solid #334155; border-radius:3px; padding:2px 4px; font-size:11px; text-align:center; font-weight:700;" onchange="onLarssonFastestChange()">
              </div>
              <div style="display:flex; align-items:center; gap:6px;">
                <span id="lbl_larsson_spans" style="color:#64748b; font-size:10px; font-weight:600;">(32, 35, 50, 58)</span>
                <span id="lbl_larsson_vals" style="font-size:11px; font-weight:700; display:inline-flex; gap:6px;">
                  <span id="larsson_val_fast" style="color:#facc15;">—</span>
                  <span id="larsson_val_slow" style="color:#38bdf8;">—</span>
                </span>
              </div>
            </div>
          </div>

          <div class="settings-section">
            <div class="settings-sec-title">🔥 MOMENTUM &amp; EXHAUSTION</div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Display day-by-day ML Climax Exhaustion probability &amp; level under mouse crosshair">
                <input type="checkbox" id="chk_settings_show_exhaustion" checked onchange="toggleShowExhaustion()">
                <span class="toggle-label" style="color:#f43f5e; font-weight:700;">Show Exhaustion on Hover</span>
              </label>
            </div>
          </div>

          <div class="settings-section">
            <div class="settings-sec-title">🎯 TRADE MARKINGS &amp; PRICE LINES</div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Show/hide Trade 1 Base EP entry arrow, stop loss, trigger, climax, and trailing stop lines">
                <input type="checkbox" id="chk_mark_t1" onchange="onChartDisplaySettingChange()">
                <span class="toggle-label" style="color:#10b981;">Trade 1 Markers &amp; Stops</span>
              </label>
            </div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Show/hide Trade 2 Undercut &amp; Reclaim / Base Breakout entry arrow and stop loss">
                <input type="checkbox" id="chk_mark_t2" onchange="onChartDisplaySettingChange()">
                <span class="toggle-label" style="color:#fbbf24;">Trade 2 Re-Entry Markers</span>
              </label>
            </div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Show/hide Trade 3 continuation entry arrow and stop loss">
                <input type="checkbox" id="chk_mark_t3" onchange="onChartDisplaySettingChange()">
                <span class="toggle-label" style="color:#a855f7;">Trade 3 Continuation Markers</span>
              </label>
            </div>
          </div>

          <div class="settings-section">
            <div class="settings-sec-title">⚡ EP CATALYST EVENTS</div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Plot visual markers across the chart for all historical EP events of this ticker">
                <input type="checkbox" id="chk_mark_all_eps" checked onchange="onToggleAllEpsChange()">
                <span class="toggle-label" style="color:#38bdf8; font-weight:700;">Show All Historical EPs</span>
              </label>
            </div>
            <div class="settings-row">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Plot visual markers only for EP events that match active table filters (V2 score, Prev Gap, etc.)">
                <input type="checkbox" id="chk_mark_filt_eps" onchange="onToggleFiltEpsChange()">
                <span class="toggle-label" style="color:#c084fc; font-weight:700;">Show Filtered EPs Only</span>
              </label>
            </div>
            <div class="settings-row" style="margin-top:4px;">
              <label class="toggle-control" style="margin:0; font-size:11px;" title="Display specific disqualification reasons on filtered EP markers and hover HUD (e.g. Violated 48H, Sub-8% Gap, Low V2)">
                <input type="checkbox" id="chk_settings_show_reasons" onchange="toggleShowFilterReasons()">
                <span class="toggle-label" style="color:#f87171; font-weight:700;">Show Disqualification Reasons</span>
              </label>
            </div>
            <input type="checkbox" id="chk_mark_eps" checked style="display:none;" onchange="onChartDisplaySettingChange()">
          </div>

          <div class="settings-section">
            <div class="settings-sec-title">⚙️ STRATEGY EXIT PARAMS</div>
            <div class="settings-row" style="justify-content:space-between;">
              <span style="font-size:11px; color:#cbd5e1;">Climax Partial %:</span>
              <select id="cfg_settings_climax_pct" onchange="onSettingsClimaxChange()" style="background:#1e293b; color:var(--gold); border:1px solid #f59e0b; padding:2px 4px; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;">
                <option value="0.25">25% Lock</option>
                <option value="0.33">33% Lock</option>
                <option value="0.50" selected>50% Lock</option>
                <option value="0.66">66% Lock</option>
                <option value="0.75">75% Lock</option>
              </select>
            </div>
            <div class="settings-row" style="justify-content:space-between; margin-top:4px;">
              <span style="font-size:11px; color:#cbd5e1;">Exhaustion Hurdle:</span>
              <select id="cfg_settings_climax_hurdle" onchange="onSettingsClimaxChange()" style="background:#1e293b; color:#38bdf8; border:1px solid #0284c7; padding:2px 4px; border-radius:4px; font-size:11px; font-weight:700; cursor:pointer;">
                <option value="2.0">&ge; 2.0 R</option>
                <option value="3.0" selected>&ge; 3.0 R</option>
                <option value="4.0">&ge; 4.0 R</option>
                <option value="5.0">&ge; 5.0 R</option>
              </select>
            </div>
          </div>
        </div>
      </div>

      <div id="chart_draw_toolbar" class="chart-draw-toolbar" style="display:none;">
        <button type="button" class="draw-btn active" id="btn_tool_cursor" onclick="setDrawTool('cursor')" title="Pan &amp; Zoom Chart (Normal Mode)"><span style="font-size:12px;">🖐️</span> Pan</button>
        <button type="button" class="draw-btn" id="btn_tool_measure" onclick="setDrawTool('measure')" title="Measure Price % &amp; Bars (Click 2 points)"><span style="font-size:12px;">📏</span> Measure</button>
        <button type="button" class="draw-btn" id="btn_tool_line" onclick="setDrawTool('line')" title="Trendline (Click start &amp; end)"><span style="font-size:12px;">📈</span> Line</button>
        <button type="button" class="draw-btn" id="btn_tool_text" onclick="setDrawTool('text')" title="Text Annotation (Click to place note)"><span style="font-size:12px;">🔤</span> Text</button>
        <button type="button" class="draw-btn" id="btn_tool_arrow" onclick="setDrawTool('arrow')" title="Arrow Pointer (Click tail &amp; head)"><span style="font-size:12px;">↗️</span> Arrow</button>
        <div style="width:1px; height:18px; background:#334155; margin:0 2px;"></div>
        <button type="button" class="draw-btn" id="btn_tool_settings" onclick="toggleChartSettings()" title="Configure Chart Displays, Markings &amp; Parameters"><span style="font-size:12px;">⚙️</span> Settings</button>
        <div style="width:1px; height:18px; background:#334155; margin:0 2px;"></div>
        <button type="button" class="draw-btn draw-btn-danger" onclick="clearAllDrawings()" title="Clear all drawings on chart"><span style="font-size:12px;">🗑️</span> Clear</button>
      </div>
      <svg id="draw_canvas" style="position:absolute; inset:0; width:100%; height:100%; pointer-events:none; z-index:20; overflow:hidden;">
        <defs>
          <marker id="arrowhead" markerWidth="9" markerHeight="7" refX="8" refY="3.5" orient="auto">
            <polygon points="0 0, 9 3.5, 0 7" fill="#38bdf8" />
          </marker>
        </defs>
        <g id="draw_elements"></g>
        <g id="draw_preview"></g>
      </svg>
      <svg id="larsson_ribbon_svg" style="position:absolute; inset:0; width:100%; height:100%; pointer-events:none; z-index:12; overflow:hidden;">
        <g id="larsson_ribbon_group"></g>
      </svg>
    </div>
  </div>

  <!-- 3. Right Pane: Dedicated Info & Trade Dossier Panel -->
  <div class="dossier-pane" id="dossier_pane">
    <!-- Card 0: All Historical EP Events for this Stock across 10 Years -->
    <div class="panel-card" id="card_ticker_history" style="display:none; background:#0f172a; border:1px solid #0284c7; box-shadow:0 0 10px rgba(2,132,199,0.2);">
      <div class="panel-card-title" style="border-bottom:1px solid #1e293b; padding-bottom:6px;">
        <span style="color:#38bdf8;">📅 All Historical EPs for <b id="dossier_hist_sym" style="color:#fff;">SYM</b></span>
        <span id="dossier_hist_count" class="pctile-badge pctile-high" style="font-size:10px;">0 Events</span>
      </div>
      <div style="font-size:11px; color:#94a3b8; line-height:1.4;">
        Click any historical date below to immediately load that EP setup, chart, and multi-leg trade dossier:
      </div>
      <div id="dossier_hist_chips" style="display:flex; flex-wrap:wrap; gap:6px; margin-top:2px;"></div>
    </div>

    

    <!-- Card 1: Combined Multi-Leg Strategy Stats -->
    <div class="panel-card" id="card_portfolio_stats">
      <div class="panel-card-title">
        <span>🏆 Combined Multi-Leg Strategy Stats</span>
        <span style="color:var(--cyan); font-size:10px;">747 Trades · Progressive Sizing (2016–2026)</span>
      </div>
      <div style="font-size:10.5px; color:#94a3b8; margin-bottom:8px; line-height:1.4;">
        Multi-Leg Compounder System (Trade 1 Base + Trade 2/3 Yellow Re-Entries with Streak Sizing). Converts -1R stops into +30R runners.
      </div>
      <div class="portfolio-grid">
        <div class="port-box">
          <span class="port-lbl">Total Strategy P&L</span>
          <span class="port-val" style="color:var(--gold);">+2,840.0 R</span>
          <span class="port-sub">+1,989.3 R Compounded</span>
        </div>
        <div class="port-box">
          <span class="port-lbl">EV (Expectancy)</span>
          <span class="port-val" style="color:var(--green);">-- R</span>
          <span class="port-sub">Per Trade (+3.95R Raw)</span>
        </div>
        <div class="port-box">
          <span class="port-lbl">Trade Win Rate</span>
          <span class="port-val" style="color:var(--accent);">34.2%</span>
          <span class="port-sub">Multi-Leg Runners</span>
        </div>
        <div class="port-box">
          <span class="port-lbl">Deepest Drawdown</span>
          <span class="port-val" style="color:var(--green);">-8.00 R</span>
          <span class="port-sub">-16.59 R via Streak Sizing</span>
        </div>
        <div class="port-box">
          <span class="port-lbl">Profit Factor</span>
          <span class="port-val" style="color:var(--cyan);">10.54</span>
          <span class="port-sub">Gain/Loss Ratio</span>
        </div>
        <div class="port-box">
          <span class="port-lbl">Avg Win / Loss</span>
          <span class="port-val" style="font-size:11px;">+8.8R / -0.5R</span>
          <span class="port-sub">Throttled Downside</span>
        </div>
      </div>
    </div>

    
    <!-- AI Scores -->
    <div style="padding:10px 14px; border-bottom:1px solid #1c2538;">
      <div style="font-weight:700; color:#cbd5e1; margin-bottom:5px; display:flex; justify-content:space-between; align-items:center;">
        <span>🤖 AI Predictive Targets (V2 Rolling)</span>
      </div>
      <div style="display:flex; flex-direction:column; gap:10px;" id="ai_grid">
         
         <!-- V2 Rolling -->
         <div style="background:#0f172a; padding:8px; border-radius:6px; border:1px solid #38bdf8;">
             <div style="font-size:11px; color:#38bdf8; font-weight:bold; margin-bottom:6px; display:flex; justify-content:space-between; align-items:center;">
                 <span>V2 Rolling ML</span>
                 <span style="color:#e2e8f0; font-weight:bold; background:#0369a1; padding:2px 6px; border-radius:10px; font-size:10px;" id="epDaysValBadge">Day 5</span>
             </div>
             
             <!-- THE SLIDER -->
             <div style="display:flex; align-items:center; gap:8px; margin-bottom:8px;">
                 <input type="range" id="epSlider" min="1" max="20" value="5" style="flex:1; cursor:pointer;" oninput="onSliderMove(this.value)">
             </div>
             
             <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-bottom:2px;">
                 <span style="color:#94a3b8;">+50% Target:</span>
                 <span id="ai_v2_50" style="color:#cbd5e1; font-weight:700;">--%</span>
             </div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px;">
                 <span style="color:#94a3b8;">+100% Target:</span>
                 <span id="ai_v2_100" style="color:var(--green); font-weight:700;">--%</span>
             </div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-top:2px;">
                 <span style="color:#94a3b8;">+150% Target:</span>
                 <span id="ai_v2_150" style="color:var(--cyan); font-weight:700;">--%</span>
             </div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-top:2px;">
                 <span style="color:#94a3b8;">+200% Target:</span>
                 <span id="ai_v2_200" style="color:#a855f7; font-weight:700;">--%</span>
             </div>
             <div style="border-top:1px dashed #334155; margin: 5px 0 3px 0;"></div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px;" title="ML point-in-time predicted 20-session forward Maximum Favorable Excursion (peak upside % over next 20 bars)">
                 <span style="color:#94a3b8;">🎯 20D MFE (Peak):</span>
                 <span id="ai_v2_mfe" style="color:#10b981; font-weight:700;">--%</span>
             </div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-top:2px;" title="ML point-in-time predicted 20-session forward Maximum Adverse Excursion (drawdown cushion % over next 20 bars)">
                 <span style="color:#94a3b8;">🛑 20D MAE (Cushion):</span>
                 <span id="ai_v2_mae" style="color:#ef4444; font-weight:700;">--%</span>
             </div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-top:2px;" title="ML predicted sequence: whether 20-session peak high (MFE) or trough low (MAE) is more likely to arrive first">
                 <span style="color:#94a3b8;">⚡ First Arrival:</span>
                 <span id="ai_v2_seq" style="color:#38bdf8; font-weight:700;">--</span>
             </div>
             <div style="display:flex; justify-content:space-between; font-size:11.5px; margin-top:2px;" title="Option B: Probability of price reaching +2.0R institutional target before hitting -1.0R stop loss within 20 sessions">
                 <span style="color:#94a3b8;">🎯 2R Before Stop:</span>
                 <span id="ai_v2_barrier" style="color:#38bdf8; font-weight:700;">--</span>
             </div>
         </div>

         <div id="ai_adv_warnings" style="margin-top: 5px; font-weight: bold; font-size: 11px; display: none;">
             <div id="ai_dynamic_stop" style="color: #f59e0b; padding: 4px; border: 1px solid #f59e0b; border-radius: 4px; display: none; text-align: center;">🤖 ML Trailing Stop (10th %ile MAE): <span id="ai_stop_val"></span></div>
             <div id="ai_exhaustion" style="color: #8b5cf6; padding: 4px; border: 1px solid #8b5cf6; border-radius: 4px; display: none; text-align: center; margin-top: 5px;">🔥 EXHAUSTION: <span id="ai_exh_val"></span></div>
             <div id="ai_reentry" style="color: #34d399; padding: 4px; border: 1px solid #34d399; border-radius: 4px; display: none; text-align: center; margin-top: 5px;">♻️ ML TRADE 2/3 RE-ENTRY: <span id="ai_reentry_val"></span></div>
         </div>

      </div>
    <!-- Card: Fundamental Catalyst & SEC EDGAR Filings -->
    <div class="panel-card" id="card_catalyst" style="display:none; border-color:#8b5cf6;">
      <div class="panel-card-title">
        <span style="color:#c084fc;">📰 Fundamental Catalyst &amp; SEC EDGAR</span>
        <span id="cat_tier_badge" class="pctile-badge pctile-high" style="background:#2e1065; color:#c4b5fd; border:1px solid #7c3aed; font-size:10px;">Tier-1 Catalyst</span>
      </div>
      <div style="display:flex; flex-direction:column; gap:8px;">
        <div style="background:#131722; border-left:3px solid #8b5cf6; padding:8px 10px; border-radius:4px;">
          <div style="font-size:10px; color:#94a3b8; text-transform:uppercase; font-weight:700;" id="cat_category">Catalyst Category</div>
          <div style="font-size:12px; font-weight:700; color:#fff; margin-top:2px;" id="cat_headline">Headline Loading...</div>
        </div>
        <div style="font-size:11px; color:#cbd5e1; line-height:1.45; background:#0b0e14; padding:8px 10px; border-radius:4px; border:1px solid #1e283d;">
          <div style="font-size:10px; color:#38bdf8; font-weight:700; margin-bottom:4px; text-transform:uppercase;">🏛️ Institutional Trajectory Analysis:</div>
          <div id="cat_analysis">Institutional volume surge triggering structural repricing.</div>
        </div>
        <div>
          <div style="font-size:10px; color:var(--muted); text-transform:uppercase; font-weight:700; margin-bottom:4px; display:flex; justify-content:space-between;">
            <span>Official SEC EDGAR Filings (T-3 to T+1):</span>
            <span id="filing_count_badge" style="color:#38bdf8;">0 Filings</span>
          </div>
          <div id="filings_list" style="display:flex; flex-direction:column; gap:4px; font-size:10.5px;">
            <div style="color:var(--muted); font-style:italic;">No official SEC filings in window.</div>
          </div>
        </div>

        <div id="sec_news_container" style="display:flex; flex-direction:column; gap:4px; margin-top:2px;">
          <div style="font-size:10px; color:var(--muted); text-transform:uppercase; font-weight:700; display:flex; justify-content:space-between;">
            <span>Press Releases &amp; News Coverage:</span>
            <span id="news_count_badge" style="color:#c084fc;">0 Articles</span>
          </div>
          <div id="news_articles_list" style="display:flex; flex-direction:column; gap:4px; font-size:10.5px;">
          </div>
        </div>
      </div>
    </div>

    <!-- Card 2: Sector & Theme Momentum Backdrop -->
    <div class="panel-card" id="card_sec_thm" style="display:none;">
      <div class="panel-card-title">
        <span>🌐 Sector &amp; Theme Momentum Backdrop</span>
        <span id="ctx_diag_badge" class="pctile-badge pctile-high">Tailwind</span>
      </div>
      <div class="ctx-row">
        <div class="ctx-item">
          <div><span style="color:var(--muted); font-size:10px; text-transform:uppercase;">Sector: </span><span class="ctx-tag" id="ctx_sec_name" style="cursor:pointer; text-decoration:underline dotted; color:#38bdf8;" title="Click to view Sector Stock Leaderboard" onclick="openGroupStocksModal(this.textContent, 'sector')">Technology</span></div>
          <div class="ctx-pctiles">
            <span class="pctile-badge pctile-high" id="ctx_sec_m1">1M: 85th</span>
            <span class="pctile-badge pctile-high" id="ctx_sec_m3">3M: 78th</span>
          </div>
        </div>
        <div class="ctx-item">
          <div><span style="color:var(--muted); font-size:10px; text-transform:uppercase;">Theme: </span><span class="ctx-tag" id="ctx_thm_name" style="cursor:pointer; text-decoration:underline dotted; color:#c084fc;" title="Click to view Theme Stock Leaderboard" onclick="openGroupStocksModal(this.textContent, 'theme')">Semiconductors</span></div>
          <div class="ctx-pctiles">
            <span class="pctile-badge pctile-high" id="ctx_thm_m1">1M: 92nd</span>
          </div>
        </div>
        <div class="diag-pill diag-tailwind" id="ctx_diag_desc">
          Top decile institutional money flow sponsorship. High multi-quarter PEAD continuation potential.
        </div>
        <div style="display:flex; align-items:center; justify-content:space-between; margin-top:8px; padding-top:6px; border-top:1px solid #1e293b; font-size:11px;">
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="color:var(--muted); text-transform:uppercase; font-size:10px; font-weight:700;">RS Rating:</span>
            <span id="ctx_rs_badge" style="background:#1e1b4b; color:#c084fc; border:1px solid #6366f1; padding:1px 6px; border-radius:4px; font-weight:800;">RS --</span>
          </div>
          <div style="display:flex; align-items:center; gap:6px;">
            <span id="ctx_stage2_badge" style="background:#064e3b; color:#34d399; border:1px solid #059669; padding:1px 6px; border-radius:4px; font-size:10px; font-weight:700;">Stage 2</span>
            <span id="ctx_dist52_badge" style="background:#0c2340; color:#38bdf8; border:1px solid #0284c7; padding:1px 6px; border-radius:4px; font-size:10px; font-weight:700;">-0.0% 52W</span>
          </div>
        </div>
      </div>
    </div>

    <!-- Card 3: 4 Confirmation Windows Stepper -->
    <div class="panel-card" id="card_stepper" style="display:none;">
      <div class="panel-card-title">
        <span>⏳ 4 Confirmation Windows Stepper</span>
        <span id="dossier_pead_badge" style="color:var(--purple); font-size:10px;">PEAD Drift</span>
      </div>
      <div class="stepper-list">
        <div class="step-row">
          <div class="step-top"><span class="step-title">Window 1 · Day 1 Surge</span><span class="step-badge" id="w1_status" style="color:var(--green);">Elite</span></div>
          <div class="step-sub" id="w1_detail">Gap +24.3% · RVOL 5.2x · ClosePos 0.94</div>
        </div>
        <div class="step-row">
          <div class="step-top"><span class="step-title">Window 2 · Day 2 (18H Gate)</span><span class="step-badge" id="w2_status" style="color:var(--accent);">Gap &amp; Go</span></div>
          <div class="step-sub" id="w2_detail">Open +0.5% · Breakout Add Triggered</div>
        </div>
        <div class="step-row">
          <div class="step-top"><span class="step-title">Window 3 · Day 3 (48H Gate)</span><span class="step-badge" id="w3_status" style="color:var(--green);">✓ Held</span></div>
          <div class="step-sub" id="w3_detail">Upper 50% Body Absorbed · No Breach</div>
        </div>
        <div class="step-row">
          <div class="step-top"><span class="step-title">Window 4 · Day 5 Leg</span><span class="step-badge" id="w4_status" style="color:var(--gold);">+9.8% Leg</span></div>
          <div class="step-sub" id="w4_detail">Held D1 Low · MFE +12.4%</div>
        </div>
      </div>
    </div>

    <!-- Card 4: Trade 1: Base EP Execution Dossier -->
    <div class="panel-card" id="card_trade_exec" style="display:none;">
      <div class="panel-card-title">
        <span>🛡️ Trade 1: Base EP Plan &amp; Exit</span>
        <span id="tr_exec_status" style="color:var(--gold); font-size:10px;">+1.88 R</span>
      </div>
      <div class="trade-plan-grid">
        <div class="tp-row"><span class="tp-lbl" id="lbl_tr_entry">Entry:</span><span class="tp-val" id="tr_entry">$0.00</span></div>
        <div class="tp-row"><span class="tp-lbl">Initial Stop (D1 Low):</span><span class="tp-val" id="tr_stop" style="color:var(--red);">$0.00 (-0.0% risk)</span></div>
        <div class="tp-row"><span class="tp-lbl" id="lbl_tr_add">Pyramid Add:</span><span class="tp-val" id="tr_add" style="color:var(--green);">$0.00</span></div>
        <div style="border-top:1px dashed #232d42; margin: 4px 0;"></div>
        <div class="tp-row"><span class="tp-lbl">Exit Date &amp; Trigger:</span><span class="tp-val" id="tr_exit_price" style="color:#38bdf8;">$0.00 on YYYY-MM-DD</span></div>
        <div class="tp-row"><span class="tp-lbl">Exit Reason:</span><span class="tp-val" id="tr_exit_reason">Larsson Blue Flip</span></div>
        <div class="tp-row" id="row_tr1_climax" style="display:none;"><span class="tp-lbl" style="color:var(--gold);">🎯 ML Climax Partial:</span><span class="tp-val" id="tr1_climax_val" style="color:var(--gold);">50% sold at $0.00 (+0.00R)</span></div>
        <div class="tp-row" id="row_tr1_trailer" style="display:none;"><span class="tp-lbl" style="color:#f59e0b;">🤖 ML Trailing Stop:</span><span class="tp-val" id="tr1_trailer_val" style="color:#f59e0b;">16.8% buffer ($0.00)</span></div>
        <div class="tp-row"><span class="tp-lbl">Hold Duration:</span><span class="tp-val" id="tr_hold">0 sessions</span></div>
        <div class="tp-row" id="row_sma50_adh" style="display:none;"><span class="tp-lbl">50-SMA Baseline Held:</span><span class="tp-val" id="tr_sma50_adh" style="color:var(--cyan);">0% of trend</span></div>
        <div class="tp-row"><span class="tp-lbl">Trade 1 Result:</span><span class="tp-val" id="tr_result" style="color:var(--gold); font-size:12px;">+0.0% (+0.00 R)</span></div>
      </div>
    </div>

    <!-- Card 4b: Day 5 V2 Machine Learning Intelligence -->
    <div class="panel-card" id="card_v2_ml" style="display:none; background:#0f172a; border:1px solid #1e293b;">
      <div class="panel-card-title">
        <span>🤖 Day 5 V2 ML Conviction &amp; Tail Targets</span>
        <span id="v2_status_badge" class="pctile-badge pctile-high" style="font-size:10px;">P(+50%): 0.0%</span>
      </div>
      <div class="trade-plan-grid">
        <div class="tp-row">
          <span class="tp-lbl">Target &ge; +50% Move:</span>
          <span class="tp-val" id="v2_prob_50" style="font-weight:700; color:var(--green);">0.0%</span>
        </div>
        <div class="tp-row">
          <span class="tp-lbl">Target &ge; +100% (Doubler):</span>
          <span class="tp-val" id="v2_prob_100" style="font-weight:700; color:#38bdf8;">0.0%</span>
        </div>
        <div class="tp-row">
          <span class="tp-lbl">Target &ge; +150% Move:</span>
          <span class="tp-val" id="v2_prob_150" style="font-weight:700; color:var(--purple);">0.0%</span>
        </div>
        <div class="tp-row">
          <span class="tp-lbl">Target &ge; +200% (Triple):</span>
          <span class="tp-val" id="v2_prob_200" style="font-weight:700; color:var(--gold);">0.0%</span>
        </div>
        <div style="border-top:1px dashed #232d42; margin: 4px 0;"></div>
        <div class="tp-row">
          <span class="tp-lbl">Day 5 Pyramid Conviction:</span>
          <span class="tp-val" id="v2_pyramid_verdict" style="font-weight:700;">--</span>
        </div>
        <div class="tp-row">
          <span class="tp-lbl">Toxicity Filter:</span>
          <span class="tp-val" id="v2_toxicity_verdict">--</span>
        </div>
        <div class="tp-row" id="row_v2_dyn_stop">
          <span class="tp-lbl">Dynamic Quantile Stop:</span>
          <span class="tp-val" id="v2_dyn_stop_val" style="color:#f59e0b;">--</span>
        </div>
        <div class="tp-row" id="row_v2_mfe_20d" title="ML point-in-time predicted 20-session forward Maximum Favorable Excursion (peak upside % over next 20 bars)">
          <span class="tp-lbl">🎯 20D Max Excursion (MFE):</span>
          <span class="tp-val" id="v2_mfe_20d_val" style="color:#10b981; font-weight:700;">--</span>
        </div>
        <div class="tp-row" id="row_v2_mae_20d" title="ML point-in-time predicted 20-session forward Maximum Adverse Excursion (drawdown cushion % over next 20 bars)">
          <span class="tp-lbl">🛑 20D Adverse Cushion (MAE):</span>
          <span class="tp-val" id="v2_mae_20d_val" style="color:#ef4444; font-weight:700;">--</span>
        </div>
        <div class="tp-row" id="row_v2_seq_20d" title="ML predicted sequence: whether 20-session peak high (MFE) or trough low (MAE) is more likely to arrive first">
          <span class="tp-lbl">⚡ 20D First Arrival:</span>
          <span class="tp-val" id="v2_seq_20d_val" style="color:#38bdf8; font-weight:700;">--</span>
        </div>
        <div class="tp-row" id="row_v2_barrier_20d" title="Option B Barrier Model: ML predicted probability of touching +2.0R target before touching -1.0R Day 1 Low stop loss in next 20 sessions (AUC 0.772, Acc 86.6%)">
          <span class="tp-lbl">🎯 2R Target vs Stop:</span>
          <span class="tp-val" id="v2_barrier_20d_val" style="color:#38bdf8; font-weight:700;">--</span>
        </div>
      </div>
    </div>

    <!-- Card 5: Trade 2 & 3: Yellow Re-Entry (Multi-Leg PEAD) Dossier -->
    <div class="panel-card" id="card_trade2_exec" style="display:none;">
      <div class="panel-card-title">
        <span>🔄 Trade 2 &amp; 3: Yellow Re-Entry (Multi-Leg)</span>
        <span id="t2_status_pill" style="color:var(--cyan); font-size:10px;">Re-Entry Active</span>
      </div>
      <div class="trade-plan-grid" id="t2_details_box">
        <div style="font-weight:700; color:var(--gold); font-size:10px; text-transform:uppercase;">Leg 2 (Trade 2):</div>
        <div class="tp-row"><span class="tp-lbl">Re-Entry Date &amp; Price:</span><span class="tp-val" id="t2_entry_val">$0.00 on YYYY-MM-DD</span></div>
        <div class="tp-row"><span class="tp-lbl">Stop Loss (5D Swing Low):</span><span class="tp-val" id="t2_stop_val" style="color:var(--red);">$0.00 (-0.0% risk)</span></div>
        <div class="tp-row"><span class="tp-lbl">Consolidation Period:</span><span class="tp-val" id="t2_blue_days">0 sessions (Held &le;50% retrace)</span></div>
        <div class="tp-row"><span class="tp-lbl">Trade 2 Exit:</span><span class="tp-val" id="t2_exit_val" style="color:#38bdf8;">$0.00 on YYYY-MM-DD</span></div>
        <div class="tp-row"><span class="tp-lbl">Trade 2 Return / R:</span><span class="tp-val" id="t2_return_val" style="color:var(--gold);">+0.0% (+0.00 R)</span></div>
        <div class="tp-row" id="row_t2_ml_score" style="display:none;"><span class="tp-lbl">ML Re-Entry Score:</span><span class="tp-val" id="t2_ml_score_val" style="color:var(--cyan);">0.0%</span></div>

        <!-- Optional Leg 3 Section -->
        <div id="t3_section" style="display:none; flex-direction:column; gap:4px; margin-top:4px; padding-top:4px; border-top:1px dashed #232d42;">
          <div style="font-weight:700; color:#38bdf8; font-size:10px; text-transform:uppercase;">Leg 3 (Trade 3 Runner):</div>
          <div class="tp-row"><span class="tp-lbl">T3 Entry Date &amp; Price:</span><span class="tp-val" id="t3_entry_val">$0.00 on YYYY-MM-DD</span></div>
          <div class="tp-row"><span class="tp-lbl">Stop Loss:</span><span class="tp-val" id="t3_stop_val" style="color:var(--red);">$0.00</span></div>
          <div class="tp-row"><span class="tp-lbl">T3 Exit:</span><span class="tp-val" id="t3_exit_val" style="color:#38bdf8;">$0.00</span></div>
          <div class="tp-row"><span class="tp-lbl">Trade 3 Return / R:</span><span class="tp-val" id="t3_return_val" style="color:var(--gold);">+0.0% (+0.00 R)</span></div>
        </div>

        <div style="border-top:1px dashed #232d42; margin: 4px 0;"></div>
        <div class="tp-row"><span class="tp-lbl" style="font-weight:700; color:#fff;">Combined Sequence Net R:</span><span class="tp-val" id="t2_combined_net_r" style="color:var(--green); font-size:13px; font-weight:700;">+0.00 R</span></div>
      </div>
      <div id="t2_none_msg" style="display:none; color:var(--muted); font-size:11px; font-style:italic;">
        No Second-Leg Re-Entry detected (did not re-flip Yellow within 45 sessions or retracement exceeded 50%).
      </div>
    </div>
  </div>
</div>

<!-- Playbook Handbook Modal -->
<div class="modal-overlay" id="handbook_modal" onclick="closeHandbook(event)">
  <div class="modal-box" style="max-width: 980px;" onclick="event.stopPropagation()">
    <div class="modal-header">
      <div class="modal-title">
        <span>📘 Episodic Pivot (EP) Institutional Playbook &amp; Trading Handbook</span>
      </div>
      <div style="display:flex; align-items:center; gap:10px;">
        <a href="/api/download_handbook" target="_blank" class="handbook-btn" style="background:#065f46; border-color:#059669; color:#34d399; text-decoration:none; padding:4px 10px; font-size:11px;">📄 Download PDF Report</a>
        <button class="modal-close" onclick="closeHandbook()">&times;</button>
      </div>
    </div>
    <div class="modal-body">
      <div class="hb-quote">
        "An Episodic Pivot is not a technical pattern. It is an institutional repricing event where a massive fundamental catalyst alters a company's earnings trajectory, forcing multi-billion-dollar institutions to accumulate over several quarters." — Pradeep Bonde
      </div>

      <div class="modal-h2">1. Executive Summary &amp; Quantitative Benchmarks (10-Year Study: 2016–2026)</div>
      <p style="margin:0 0 6px 0; color:#94a3b8;">
        Across <strong>6,501 historical EP setups</strong> evaluated over a full decade, strict zero-lookahead point-in-time machine learning, asymmetric cost-sensitive loss calibration, and progressive trade management convert momentum into persistent mathematical positive expectancy:
      </p>
      <table class="hb-table">
        <thead>
          <tr>
            <th>Strategy Execution Mode</th>
            <th style="text-align:center;">Trades</th>
            <th style="text-align:center;">Win Rate</th>
            <th style="text-align:center;">EV (R)</th>
            <th style="text-align:center;">Profit Factor</th>
            <th style="text-align:center;">Total P&amp;L</th>
            <th style="text-align:center;">Max Drawdown</th>
          </tr>
        </thead>
        <tbody>
          <tr style="background:#132035;">
            <td><strong>Pinnacle Elite (T1 Delayed + Day 5 Pyramid)</strong><br/><span class="hb-sub">Apex Alpha · Breakout Confirmation + V2 Add</span></td>
            <td style="text-align:center;">461</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">39.5%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+1.51 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">2.99</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+697.2 R</td>
            <td style="text-align:center; color:#38bdf8; font-weight:700;">-25.9 R</td>
          </tr>
          <tr style="background:#132035;">
            <td><strong>Pinnacle Elite 48H Held (T1 Delayed + Pyramid)</strong><br/><span class="hb-sub">Ultra Quality · Held Upper 50% Body by Day 3</span></td>
            <td style="text-align:center;">438</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">40.6%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+1.56 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">3.06</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+683.5 R</td>
            <td style="text-align:center; color:#38bdf8; font-weight:700;">-23.5 R</td>
          </tr>
          <tr>
            <td><strong>Pinnacle Elite (T1 Delayed Standard 1.0x)</strong><br/><span class="hb-sub">Lowest Drawdown · Bypasses 535 Gap Traps</span></td>
            <td style="text-align:center;">461</td>
            <td style="text-align:center; color:#38bdf8; font-weight:700;">41.0%</td>
            <td style="text-align:center; color:#38bdf8;">+1.14 R</td>
            <td style="text-align:center;">2.98</td>
            <td style="text-align:center;">+524.9 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">-16.9 R</td>
          </tr>
          <tr style="background:#132035;">
            <td><strong>Pinnacle Elite (T1 Delayed + ML Trailing Stop)</strong><br/><span class="hb-sub">30th %ile Dynamic Buffer · Sharp Drawdown Reduction</span></td>
            <td style="text-align:center;">461</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">46.8%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+0.98 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">2.85</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+451.8 R</td>
            <td style="text-align:center; color:#38bdf8; font-weight:700;">-16.2 R</td>
          </tr>
          <tr style="background:#132035;">
            <td><strong>Pinnacle Elite (T1 Delayed + ML Climax 50% Take)</strong><br/><span class="hb-sub">Locks Partial R at Peak · Runner on 50 SMA</span></td>
            <td style="text-align:center;">461</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">48.7%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+0.92 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">2.72</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+424.1 R</td>
            <td style="text-align:center; color:#38bdf8; font-weight:700;">-17.5 R</td>
          </tr>
          <tr>
            <td><strong>Pinnacle Elite (Continuation Mode: T2 &amp; 3 ML)</strong><br/><span class="hb-sub">Dual-Window ML Continuations · Skip Day 1 Gap Risk</span></td>
            <td style="text-align:center;">849</td>
            <td style="text-align:center;">27.4%</td>
            <td style="text-align:center;">+0.44 R</td>
            <td style="text-align:center;">1.77</td>
            <td style="text-align:center;">+377.6 R</td>
            <td style="text-align:center;">-76.1 R</td>
          </tr>
          <tr style="background:#132035;">
            <td><strong>Pinnacle Elite (Combined AI Optimal: T1 Del + T2/3)</strong><br/><span class="hb-sub">Complete Multi-Leg System · Full Capital Compounding</span></td>
            <td style="text-align:center;">1,310</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">31.7%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+0.82 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">2.28</td>
            <td style="text-align:center; color:#fbbf24; font-weight:700;">+1,074.8 R</td>
            <td style="text-align:center;">-85.6 R</td>
          </tr>
          <tr style="background:#132035;">
            <td><strong>All EP Events (AI Optimal System: T1 Del + T2/3)</strong><br/><span class="hb-sub">Full 10-Year Universe AI Enhanced (8,440 Trades)</span></td>
            <td style="text-align:center;">8,440</td>
            <td style="text-align:center;">30.7%</td>
            <td style="text-align:center; color:#38bdf8; font-weight:700;">+0.54 R</td>
            <td style="text-align:center;">1.83</td>
            <td style="text-align:center; color:#fbbf24; font-weight:700;">+4,516.3 R</td>
            <td style="text-align:center;">-472.6 R</td>
          </tr>
        </tbody>
      </table>

      <div class="modal-h2">2. The 8 Institutional Trader Archetypes</div>
      <p style="margin:0 0 6px 0; color:#94a3b8;">
        Different market sectors and themes exhibit distinct volatility, overhead supply, and liquidity traits. The framework stratifies all EPs into 8 tailored archetypes:
      </p>
      <table class="hb-table">
        <thead>
          <tr>
            <th style="width:18%;">Trader Archetype</th>
            <th style="width:28%;">Core Selection Filter</th>
            <th style="width:24%;">Empirical Profile</th>
            <th style="width:30%;">Tailored Trade Management</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td><strong style="color:#38bdf8;">💎 Pinnacle Elite</strong><br/><span class="hb-sub">Apex Quality</span></td>
            <td>Winning Sector/Theme + ClosePos &ge; 0.65 + RVOL &ge; 2.5x + Gap &ge; 5% + Tailwind &ge; 50th</td>
            <td>Highest institutional accumulation density. 41.0% WR, +1.51R EV, 2.99 PF, -25.9R Max DD.</td>
            <td><b>Primary Recommendation:</b> Delayed Breakout Entry on Days 2–5 with Day 5 V2 Pyramiding (+50% size). Trail 50 SMA.</td>
          </tr>
          <tr>
            <td><strong style="color:#34d399;">🚀 Multi-Quarter Compounders</strong><br/><span class="hb-sub">Mega Leaders</span></td>
            <td>Top Clusters (AI, Semis, Biotech, Hardware, Nuclear) + Secular Accumulation</td>
            <td>Sustained institutional accumulation over 6–18 months. Low overhead supply resistance.</td>
            <td><strong>Disable exhaustion exits.</strong> Give wide latitude; trail exclusively with institutional 50 SMA baseline.</td>
          </tr>
          <tr>
            <td><strong style="color:#c084fc;">🌟 Emerging Leaders</strong><br/><span class="hb-sub">Velocity &amp; Power</span></td>
            <td>Sector/Theme Momentum &ge; 65th percentile (1M or 3M) + RVOL &ge; 2.5x + ClosePos &ge; 0.65</td>
            <td>Fastest initial velocity thrust (Days 1–20). High relative alpha generation.</td>
            <td>Lock dynamic stop after +2.0 R gain. Enforce strict volume dry-up on Trade 2 pullbacks.</td>
          </tr>
          <tr>
            <td><strong style="color:#fbbf24;">⭐ Institutional Sweet Spot</strong><br/><span class="hb-sub">Core Momentum</span></td>
            <td>RVOL &ge; 3.0x + Gap &ge; 6% + ClosePos &ge; 0.65</td>
            <td>Core liquid mid/large cap institutional sponsorship without theme restrictions.</td>
            <td>Full mechanical baseline execution with multi-leg compounder add-ons.</td>
          </tr>
          <tr>
            <td><strong style="color:#f87171;">🔄 Neglected Turnarounds</strong><br/><span class="hb-sub">Deep Value</span></td>
            <td>6M Pre-EP Drift &le; -15% + RVOL &ge; 4.0x + ClosePos &ge; 0.70</td>
            <td>Heavy multi-year overhead trapped supply. Frequent sharp retracements.</td>
            <td><strong>Milestone profit taking:</strong> Exit 50% into initial +30% to +50% surge. Tight re-entry filters.</td>
          </tr>
          <tr>
            <td><strong style="color:#f59e0b;">⚡ High-Beta Momentum</strong><br/><span class="hb-sub">Fast Velocity</span></td>
            <td>High-Beta Themes (Crypto Miners, Quantum, Solar, Clean Energy) + RVOL &ge; 3.5x</td>
            <td>Extreme volatility and rapid multi-week surges, followed by sharp mean-reversions.</td>
            <td>Fast dynamic stop trailing (10th %ile MAE) to lock in gains before sharp reversals.</td>
          </tr>
          <tr>
            <td><strong style="color:#38bdf8;">🛡️ Conservative Swing</strong><br/><span class="hb-sub">Low Churn &amp; Peace of Mind</span></td>
            <td>Strong Close (&ge;0.65) + Wait for Day 1 High Breakout confirmation on Days 2–5</td>
            <td>Avoids 992 Day 2 gap-and-crap traps; higher win rate (36.2%) and lower churn.</td>
            <td>Place stop-buy order at Day 1 High. Cancel if Day 1 Low is breached. Hard stop at Day 1 Low.</td>
          </tr>
          <tr>
            <td><strong style="color:#fbbf24;">⚡ Delayed Reaction (DRE)</strong><br/><span class="hb-sub">Bonde Turnaround</span></td>
            <td>Weak Day 1 Close (&lt;0.65) on massive volume + Day 1 High Breakout on Days 2–5</td>
            <td>Filters out 62% of failed gaps; transforms -0.30R toxic fade into +0.86R EV powerhouse.</td>
            <td>Never buy Day 1 close. Buy breakout of Day 1 High while holding Day 1 Low. Tight stop (~7.4%).</td>
          </tr>
        </tbody>
      </table>

      <div class="modal-h2">3. Interactive Trade Management Architecture &amp; Execution Rules</div>
      <ul class="hb-list">
        <li><strong>A. Trade 1 Execution: Delayed Breakout vs. Day 1 Close Entry:</strong>
          <ul>
            <li><strong>The 48H Lookahead Dilemma:</strong> Entering on Day 1 Close while filtering by <i>48H Upper Body Absorption</i> is mathematically invalid in live trading because the 48-hour absorption state cannot be known until Day 3 close. Testing reveals that without lookahead, Day 1 Close baseline delivers +0.79 R EV with a -45.0 R Max Drawdown.</li>
            <li><strong>The Delayed Breakout Solution:</strong> Rather than blindly buying Day 1 Close into overnight reversal risk, the trader places a <strong>stop-buy order above Day 1 High</strong> on Days 2 to 5. Price must confirm absorption and buying power before capital is committed.</li>
            <li><strong>Defensive Invalidation:</strong> If price breaches Day 1 Low before breaking out, the stop-buy order is immediately cancelled. <b>535 false breakout traps and gap collapses are avoided with ZERO capital risked!</b></li>
            <li><strong>Empirical Superiority:</strong> Win rate leaps from <b>34.6% to 41.0%</b>, Profit Factor expands to <b>2.98</b>, and Max Drawdown collapses from <b>-45.0 R to just -16.9 R (a 62.4% drawdown reduction!)</b>.</li>
          </ul>
        </li>
        <li><strong>B. Zero-Lookahead Machine Learning Dynamic Stop Loss:</strong>
          <ul>
            <li><strong>Digestion Shelf Anchoring:</strong> Instead of risking the entire wide distance down to Day 1 Low (averaging 11.2%), the stop loss is anchored at the <b>multi-day consolidation shelf low</b> formed during the absorption window.</li>
            <li><strong>10th Percentile MAE Quantile Regressor:</strong> Trained LightGBM regressor calculates the maximum adverse excursion required for genuine winners, sizing stop distance adaptively (8.5% to 9.2% average risk).</li>
            <li><strong>The +2.0 R Hurdle:</strong> In trade management, the stop remains fixed at the shelf low until unrealized profit reaches at least <b>+2.0 R</b>, preventing premature choking of natural pullback wicks.</li>
          </ul>
        </li>
        <li><strong>C. Day 5 V2 Conviction &amp; Progressive Pyramiding (+50% Size):</strong>
          <ul>
            <li><strong>The Signal:</strong> On Day 5 close, the V2 Ordinal Model computes <code>prob_50</code> (rolling probability of reaching +50% gain) utilizing post-gap price action, volume dry-up, and sector tailwinds.</li>
            <li><strong>The Add Tranche:</strong> If <code>prob_50 &ge; 0.20</code>, an institutional add of <b>+50% position size</b> is executed, compounding into confirmed strength.</li>
            <li><strong>Alpha &amp; Drawdown Dynamics:</strong> Pyramiding surges EV from <b>+1.14 R to +1.51 R</b> (+32.5% expectancy boost) and total net profit from <b>+524.9 R to +697.2 R</b>. Because additions occur exclusively on confirmed winners, Max Drawdown only increases from <b>-16.9 R to -25.9 R</b>, maintaining an outstanding <b>2.99 Profit Factor</b>.</li>
          </ul>
        </li>
        <li><strong>D. Dual-Window Continuation Architecture (Trade 2 &amp; 3):</strong>
          <ul>
            <li><strong>Track A: Early High Tight Flag (HTF) Continuation (Days 3–25):</strong> Pullback holds within 18% of the initial pole high, digesting on declining volume. Enters on flag breakout. Tested: <b>+0.97 R EV, +5.92 R avg win</b>.</li>
            <li><strong>Track B: Secondary Base Ribbon Re-Entry (Days 10–65):</strong> Intermediate ribbon (8, 12, 16, 21) turns Blue/Gray for consolidation. Triggers on the subsequent Yellow re-flip. Tested: <b>+0.44 R EV across 849 trades</b>.</li>
            <li><strong>Independent Lifecycle:</strong> Continuations are searched from Day 3 post-EP without waiting for Trade 1's 50 SMA breakdown, capturing second and third legs on monster runners.</li>
          </ul>
        </li>
        <li><strong>E. Progressive Exposure &amp; Portfolio Drawdown Analysis:</strong>
          <ul>
            <li><strong>Standard Risk (1.0x Base):</strong> Trading Trade 1 Delayed alone yields the highest Sharpe ratio and lowest psychological stress (-16.9 R Max DD across 10 years).</li>
            <li><strong>Progressive Pyramiding (1.5x Peak Heat):</strong> Adding +50% size on confirmed winners expands Max DD by only -9.0 R (-25.9 R total) while capturing +172.3 R in incremental pure profit.</li>
            <li><strong>Full Multi-Leg Compounding (Trade 1 + 2 + 3):</strong> Expands total cumulative net profit to <b>+1,074.8 R</b> (+53% total profit growth). Max Drawdown expands to <b>-85.6 R</b> due to the lower win rate (27.4%) of secondary consolidations.</li>
          </ul>
        </li>
      </ul>

      <div class="modal-h2">4. Out-of-Sample Walk-Forward Validation Proofs (2023–2026)</div>
      <p style="margin:0 0 6px 0; color:#94a3b8;">
        All models were trained strictly on in-sample data (&le;2022) with zero lookahead bias and tested on <strong>419 out-of-sample Pinnacle setups from 2023 to 2026</strong>:
      </p>
      <table class="hb-table">
        <thead>
          <tr>
            <th>Trade Management Model</th>
            <th style="text-align:center;">Out-of-Sample EV</th>
            <th style="text-align:center;">Total OOS P&amp;L</th>
            <th style="text-align:center;">Win Rate</th>
            <th style="text-align:center;">Profit Factor</th>
            <th style="text-align:center;">Avg Win</th>
            <th style="text-align:center;">Avg Loss</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>1. Mechanical Baseline (Trade 1)</td>
            <td style="text-align:center;">+1.61 R</td>
            <td style="text-align:center;">+645.8 R</td>
            <td style="text-align:center;">45.9%</td>
            <td style="text-align:center;">4.44</td>
            <td style="text-align:center;">+4.53 R</td>
            <td style="text-align:center;">-0.86 R</td>
          </tr>
          <tr>
            <td>2. Progressive Pyramiding (<code>ml_50 &ge; 0.20</code>)</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+1.90 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+761.0 R</td>
            <td style="text-align:center;">44.9%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">4.57</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+5.41 R</td>
            <td style="text-align:center;">-0.97 R</td>
          </tr>
          <tr>
            <td>3. Dynamic Trailing Stop (+2.0R Hurdle)</td>
            <td style="text-align:center;">+0.82 R</td>
            <td style="text-align:center;">+329.4 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">51.1%</td>
            <td style="text-align:center;">2.86</td>
            <td style="text-align:center;">+2.47 R</td>
            <td style="text-align:center;">-0.90 R</td>
          </tr>
          <tr style="background:#132035;">
            <td><strong>4. Combined AI-Enhanced Optimal</strong></td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+2.05 R</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+822.4 R</td>
            <td style="text-align:center;">46.2%</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">4.71</td>
            <td style="text-align:center; color:#34d399; font-weight:700;">+5.58 R</td>
            <td style="text-align:center;">-0.92 R</td>
          </tr>
        </tbody>
      </table>

      <div class="modal-h2">5. Iconic Setup Case Studies</div>
      <ul class="hb-list">
        <li><strong>BOOT (2016-05-19) — The Multi-Leg Compounder:</strong> Trade 1 entered on Day 1 close, cleared the +2.0 R hurdle, added +50% size on Day 5 V2 conviction (86%), and exited at +2.09 R on dynamic stop hit. Consolidated for 22 sessions, re-flipped Yellow on 2016-07-19 with 36% conviction (approved by cost-sensitive ML), and gained +49.4% (+87.0 R), delivering a <strong>+89.09 R combined sequence gain</strong>.</li>
        <li><strong>SEDG (2020-02-20) — The Pandemic Re-Entry Masterclass:</strong> Base EP entered before COVID market panic, stopped out at Day 1 Low (-1.0 R). Consolidated for 22 sessions, held above 50% retracement, and re-flipped Yellow on 2020-05-04 at $107.14. Ran uninterrupted to $330+ (+36.5 R), yielding <strong>+35.5 R net sequence profit</strong>.</li>
      </ul>
    </div>
  </div>
</div>

<!-- Sector & Theme Stock Leaderboard Modal -->
<div class="modal-overlay" id="group_stocks_modal" onclick="closeGroupStocks(event)">
  <div class="modal-box" style="width:780px; max-width:92vw;" onclick="event.stopPropagation()">
    <div class="modal-header">
      <div class="modal-title">
        <span id="gs_title">📊 Stock Leaderboard</span>
        <span class="badge" id="gs_badge" style="font-size:11px; margin-left:8px; background:#1e293b; color:#cbd5e1;">0 Stocks</span>
      </div>
      <button class="modal-close" onclick="closeGroupStocks()">&times;</button>
    </div>
    <div class="modal-body" id="gs_body" style="padding:16px;">
      <div style="text-align:center; padding:30px; color:var(--muted);">Loading constituent stocks...</div>
    </div>
  </div>
</div>

<!-- Filtered Stock List Modal for Enlarged Chart Navigation -->
<div class="modal-overlay" id="enlarged_stock_list_modal" onclick="closeEnlargedStockListModal(event)">
  <div class="modal-box" style="width:1120px; max-width:96vw; height:85vh; display:flex; flex-direction:column;" onclick="event.stopPropagation()">
    <div class="modal-header" style="padding:10px 18px; display:flex; justify-content:space-between; align-items:center; background:#161d2b; border-bottom:1px solid #232f42;">
      <div style="display:flex; align-items:center; gap:12px; flex:1; flex-wrap:wrap;">
        <span style="font-size:15px; font-weight:700; color:#fff; display:flex; align-items:center; gap:6px;">
          📋 Filtered Stock List (<span id="esl_count" style="color:#38bdf8;">0</span>)
        </span>
        <div style="position:relative; width:260px;">
          <input type="text" id="esl_search" placeholder="Quick search symbol, sector, theme..." 
                 oninput="filterEnlargedStockList(this.value)" 
                 onkeydown="if(event.key==='Enter'){ const r=document.querySelector('#esl_table_body tr'); if(r) r.click(); }"
                 style="width:100%; background:#0c1017; border:1px solid #334155; border-radius:4px; padding:5px 10px 5px 28px; color:#fff; font-size:12px; outline:none;">
          <span style="position:absolute; left:8px; top:6px; font-size:12px; color:#64748b;">🔍</span>
        </div>
        <span style="font-size:11px; color:#94a3b8;" id="esl_filter_summary">Current Active Filters</span>
      </div>
      <button class="modal-close" onclick="closeEnlargedStockListModal()" style="font-size:22px; line-height:1; padding:2px 8px; cursor:pointer;">&times;</button>
    </div>
    <div style="background:#0f172a; padding:6px 18px; border-bottom:1px solid #1e293b; font-size:11px; color:#94a3b8; display:flex; justify-content:space-between; align-items:center;">
      <span>Click any row to switch chart and dossier immediately. Active ticker is highlighted.</span>
      <span>Tip: Press <kbd style="background:#1e293b; padding:1px 4px; border-radius:3px; color:#cbd5e1; border:1px solid #334155;">Esc</kbd> to close · <kbd style="background:#1e293b; padding:1px 4px; border-radius:3px; color:#cbd5e1; border:1px solid #334155;">Enter</kbd> to pick first</span>
    </div>
    <div style="flex:1; overflow-y:auto; padding:0; background:#0e121a;">
      <table class="esl-table">
        <thead style="position:sticky; top:0; z-index:10; background:#161e2e; border-bottom:1px solid #283548;">
          <tr>
            <th class="tl" onclick="sortEslBy('date')" style="cursor:pointer;" title="Sort by Date">Date ↕</th>
            <th class="tl" onclick="sortEslBy('symbol')" style="cursor:pointer;" title="Sort by Symbol">Symbol ↕</th>
            <th class="tl" style="width:50px;">Type</th>
            <th class="tl" onclick="sortEslBy('sector')" style="cursor:pointer;" title="Sort by Sector">Sector ↕</th>
            <th class="tl" onclick="sortEslBy('theme')" style="cursor:pointer;" title="Sort by Theme">Theme ↕</th>
            <th onclick="sortEslBy('gap_pct')" style="cursor:pointer;" title="Sort by Overnight Gap %">Gap % ↕</th>
            <th onclick="sortEslBy('rvol')" style="cursor:pointer;" title="Sort by Relative Volume">RVOL ↕</th>
            <th onclick="sortEslBy('close_pos')" style="cursor:pointer;" title="Sort by Close Position">ClosePos ↕</th>
            <th class="tl" onclick="sortEslBy('violated_48h')" style="cursor:pointer;" title="Sort by 48H Retracement">48H ↕</th>
            <th onclick="sortEslBy('ret_20d')" style="cursor:pointer;" title="Sort by 20D Return">20D % ↕</th>
            <th onclick="sortEslBy('ret_60d')" style="cursor:pointer;" title="Sort by 60D Return">60D % ↕</th>
            <th onclick="sortEslBy('max_gain')" style="cursor:pointer;" title="Sort by Peak Gain">Peak % ↕</th>
            <th onclick="sortEslBy('strat_r')" style="cursor:pointer;" title="Sort by Strategy R-Multiple">Strategy R ↕</th>
            <th class="tl" onclick="sortEslBy('outcome')" style="cursor:pointer;" title="Sort by Outcome">Outcome ↕</th>
            <th onclick="sortEslBy('ml_50')" style="cursor:pointer;" title="Sort by AI Conviction">AI 50% ↕</th>
          </tr>
        </thead>
        <tbody id="esl_table_body">
          <!-- Dynamically populated -->
        </tbody>
      </table>
    </div>
  </div>
</div>

<script>
let allEvents = [];
let filteredEvents = [];
let selectedSym = null, selectedDate = null;

let stratConfig = {
  t1_mode: 'delayed',
  use_trade1: true,
  use_pyramid: true,
  use_ml_climax: true,
  use_ml_stop: true,
  use_multileg: true,
  use_multileg_ml: true,
  climax_partial_pct: 0.50,
  climax_r_hurdle: 3.0
};

/* --- On-Chart Drawing Tools (Measure, Line, Text, Arrow) with Disk Persistence --- */
let currentDrawTool = 'cursor';
let drawings = [];
let drawStart = null;
let currentChartSymbol = null;

function saveCurrentDrawings() {
  const sym = currentChartSymbol || (window._currentChartEvent ? window._currentChartEvent.symbol : null);
  if (!sym) return;
  fetch('/api/annotations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol: sym, drawings: drawings })
  }).then(r => r.json()).catch(err => {
    console.error('Failed to save drawings to disk:', err);
  });
}

function loadDrawingsForSymbol(sym) {
  if (!sym) return;
  currentChartSymbol = sym;
  fetch(`/api/annotations?symbol=${encodeURIComponent(sym)}`)
    .then(r => r.json())
    .then(res => {
      if (currentChartSymbol === sym) {
        drawings = (res && Array.isArray(res.drawings)) ? res.drawings : [];
        renderAllDrawings();
      }
    })
    .catch(err => {
      console.warn('Could not load drawings for ' + sym, err);
      drawings = [];
      renderAllDrawings();
    });
}

function toggleDrawToolbar() {
  const tb = document.getElementById('chart_draw_toolbar');
  if (!tb) return;
  tb.style.display = (tb.style.display === 'none' || !tb.style.display) ? 'flex' : 'none';
}

function setDrawTool(tool) {
  currentDrawTool = tool;
  document.querySelectorAll('.draw-btn').forEach(b => b.classList.remove('active'));
  const btn = document.getElementById('btn_tool_' + tool);
  if (btn) btn.classList.add('active');

  const canvas = document.getElementById('draw_canvas');
  if (!canvas) return;
  if (tool === 'cursor') {
    canvas.style.pointerEvents = 'none';
    canvas.style.cursor = 'default';
    drawStart = null;
    clearDrawPreview();
  } else {
    canvas.style.pointerEvents = 'auto';
    canvas.style.cursor = 'crosshair';
  }
}

function clearAllDrawings() {
  drawings = [];
  drawStart = null;
  clearDrawPreview();
  renderAllDrawings();
  saveCurrentDrawings();
}

function clearDrawPreview() {
  const prev = document.getElementById('draw_preview');
  if (prev) prev.innerHTML = '';
}

function getCanvasCoords(e) {
  const canvas = document.getElementById('draw_canvas');
  if (!canvas) return { x: 0, y: 0, price: null, time: null, w: 1, h: 1 };
  const rect = canvas.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;
  const price = candleSeries ? candleSeries.coordinateToPrice(y) : null;
  let time = chart ? chart.timeScale().coordinateToTime(x) : null;
  if (time) {
    if (typeof time === 'object' && time.year) {
      const mm = String(time.month).padStart(2, '0');
      const dd = String(time.day).padStart(2, '0');
      time = `${time.year}-${mm}-${dd}`;
    } else if (typeof time === 'number') {
      const dt = new Date(time * 1000);
      if (!isNaN(dt.getTime())) {
        time = dt.toISOString().split('T')[0];
      }
    }
  }
  return { x, y, price, time, w: rect.width || 1, h: rect.height || 1 };
}

function coordForTime(t, fallbackX) {
  if (!chart || !t) return fallbackX;
  try {
    const cx = chart.timeScale().timeToCoordinate(t);
    return cx != null ? cx : fallbackX;
  } catch(e) {
    return fallbackX;
  }
}

function coordForPrice(p, fallbackY) {
  if (!candleSeries || p == null) return fallbackY;
  try {
    const cy = candleSeries.priceToCoordinate(p);
    return cy != null ? cy : fallbackY;
  } catch(e) {
    return fallbackY;
  }
}

function onCanvasMouseDown(e) {
  if (currentDrawTool === 'cursor') return;
  const pt = getCanvasCoords(e);

  if (currentDrawTool === 'text') {
    const note = prompt('Enter chart note / annotation:');
    if (note && note.trim()) {
      drawings.push({
        type: 'text',
        time: pt.time,
        price: pt.price,
        x_rel: pt.w > 0 ? pt.x / pt.w : 0.5,
        y_rel: pt.h > 0 ? pt.y / pt.h : 0.5,
        text: note.trim()
      });
      renderAllDrawings();
      saveCurrentDrawings();
    }
    setDrawTool('cursor');
    return;
  }

  if (!drawStart) {
    drawStart = pt;
  } else {
    // Second click commits drawing
    commitDrawing(drawStart, pt, currentDrawTool);
    drawStart = null;
    clearDrawPreview();
    setDrawTool('cursor');
  }
}

function onCanvasMouseMove(e) {
  if (currentDrawTool === 'cursor' || !drawStart) return;
  const pt = getCanvasCoords(e);
  renderPreviewDrawing(drawStart, pt, currentDrawTool);
}

function commitDrawing(p1, p2, tool) {
  const w = p1.w || 1000;
  const h = p1.h || 600;
  drawings.push({
    type: tool,
    t1: p1.time,
    p1: p1.price,
    t2: p2.time,
    p2: p2.price,
    x1_rel: p1.x / w,
    y1_rel: p1.y / h,
    x2_rel: p2.x / w,
    y2_rel: p2.y / h
  });
  renderAllDrawings();
  saveCurrentDrawings();
}

function renderPreviewDrawing(p1, p2, tool) {
  const prevG = document.getElementById('draw_preview');
  if (!prevG) return;
  prevG.innerHTML = buildDrawingSvg(tool, p1.x, p1.y, p2.x, p2.y, p1.price, p2.price, true);
}

function buildDrawingSvg(tool, x1, y1, x2, y2, price1, price2, isPreview) {
  if (tool === 'line') {
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#38bdf8" stroke-width="2" stroke-dasharray="${isPreview?'4 4':'none'}"/>
            <circle cx="${x1}" cy="${y1}" r="3.5" fill="#38bdf8"/>
            <circle cx="${x2}" cy="${y2}" r="3.5" fill="#38bdf8"/>`;
  }
  if (tool === 'arrow') {
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#38bdf8" stroke-width="2.5" marker-end="url(#arrowhead)"/>
            <circle cx="${x1}" cy="${y1}" r="3" fill="#38bdf8"/>`;
  }
  if (tool === 'measure') {
    const rx = Math.min(x1, x2);
    const ry = Math.min(y1, y2);
    const rw = Math.abs(x2 - x1);
    const rh = Math.abs(y2 - y1);
    const deltaP = (price1 != null && price2 != null) ? (price2 - price1) : 0;
    const pct = (price1 != null && price1 > 0 && price2 != null) ? ((price2 - price1) / price1 * 100) : 0;
    const isUp = deltaP >= 0;
    const boxColor = isUp ? 'rgba(16, 185, 129, 0.2)' : 'rgba(239, 68, 68, 0.2)';
    const strokeColor = isUp ? '#10b981' : '#ef4444';
    const tagBg = isUp ? '#065f46' : '#991b1b';
    const tagX = rx + rw / 2;
    const tagY = ry + rh / 2;
    const sign = isUp ? '+' : '';
    const label = `${sign}${pct.toFixed(2)}% (${sign}$${deltaP.toFixed(2)})`;

    return `<rect x="${rx}" y="${ry}" width="${rw}" height="${rh}" fill="${boxColor}" stroke="${strokeColor}" stroke-dasharray="3 3" stroke-width="1.5"/>
            <line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${strokeColor}" stroke-width="1.5"/>
            <circle cx="${x1}" cy="${y1}" r="3.5" fill="${strokeColor}"/>
            <circle cx="${x2}" cy="${y2}" r="3.5" fill="${strokeColor}"/>
            <g transform="translate(${tagX}, ${tagY})">
              <rect x="-75" y="-13" width="150" height="24" rx="4" fill="${tagBg}" stroke="${strokeColor}" stroke-width="1"/>
              <text x="0" y="3" text-anchor="middle" fill="#ffffff" font-size="11" font-weight="700" font-family="sans-serif">${label}</text>
            </g>`;
  }
  return '';
}

function renderAllDrawings() {
  const container = document.getElementById('draw_elements');
  const canvas = document.getElementById('draw_canvas');
  if (!container || !canvas) return;
  const rect = canvas.getBoundingClientRect();
  const w = rect.width, h = rect.height;
  if (w <= 0 || h <= 0) return;

  let html = '';
  drawings.forEach(d => {
    if (d.type === 'text') {
      const x = coordForTime(d.time, d.x_rel * w);
      const y = coordForPrice(d.price, d.y_rel * h);
      const textLen = (d.text || '').length;
      const boxW = Math.max(70, textLen * 7 + 16);
      html += `<g transform="translate(${x}, ${y})">
                 <rect x="0" y="-20" width="${boxW}" height="24" rx="4" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>
                 <text x="8" y="-4" fill="#f8fafc" font-size="11" font-weight="600" font-family="sans-serif">${d.text}</text>
                 <circle cx="0" cy="0" r="3" fill="#38bdf8"/>
               </g>`;
    } else {
      const x1 = coordForTime(d.t1, d.x1_rel * w);
      const y1 = coordForPrice(d.p1, d.y1_rel * h);
      const x2 = coordForTime(d.t2, d.x2_rel * w);
      const y2 = coordForPrice(d.p2, d.y2_rel * h);
      html += buildDrawingSvg(d.type, x1, y1, x2, y2, d.p1, d.p2, false);
    }
  });
  container.innerHTML = html;
}

function toggleChartFullscreen() {
  const ws = document.querySelector('.workspace');
  const btn = document.getElementById('btn_chart_fullscreen');
  if (!ws) return;
  const isFull = ws.classList.toggle('fullscreen-chart-mode');
  if (btn) {
    btn.innerHTML = isFull ? '🗗 Minimize' : '⛶ Enlarge';
  }
  const drawToolbar = document.getElementById('chart_draw_toolbar');
  if (drawToolbar) {
    drawToolbar.style.display = isFull ? 'flex' : 'none';
  }
  if (!isFull) {
    const p = document.getElementById('chart_settings_panel');
    if (p) p.style.display = 'none';
    const b = document.getElementById('btn_chart_settings');
    if (b) b.classList.remove('active');
    const bTool = document.getElementById('btn_tool_settings');
    if (bTool) bTool.classList.remove('active');
  }
  const updateLayoutAndRibbon = () => {
    const container = document.getElementById('chart-container');
    if (chart && container) {
      chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
    }
    requestAnimationFrame(() => {
      renderAllDrawings();
      scheduleLarssonRender();
    });
  };
  setTimeout(updateLayoutAndRibbon, 50);
  setTimeout(updateLayoutAndRibbon, 200);
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    const eslModal = document.getElementById('enlarged_stock_list_modal');
    if (eslModal && eslModal.classList.contains('active')) {
      closeEnlargedStockListModal();
      return;
    }
    const p = document.getElementById('chart_settings_panel');
    if (p && p.style.display !== 'none') {
      p.style.display = 'none';
      const b = document.getElementById('btn_chart_settings');
      if (b) b.classList.remove('active');
      const bTool = document.getElementById('btn_tool_settings');
      if (bTool) bTool.classList.remove('active');
      return;
    }
    if (currentDrawTool !== 'cursor') {
      setDrawTool('cursor');
      return;
    }
    const ws = document.querySelector('.workspace');
    if (ws && ws.classList.contains('fullscreen-chart-mode')) {
      toggleChartFullscreen();
    }
  }
  if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight' || e.key === 'ArrowDown' || e.key === 'ArrowUp' || e.key === 'j' || e.key === 'k' || e.key === ' ') && !e.ctrlKey && !e.metaKey && !e.altKey) {
    if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
    const ws = document.querySelector('.workspace');
    const isFs = ws && ws.classList.contains('fullscreen-chart-mode');
    if (e.key === 'ArrowDown' || e.key === 'j' || e.key === ' ' || (isFs && e.key === 'ArrowRight')) {
      e.preventDefault();
      stepFilteredStock(1);
      const sel = document.querySelector('tbody tr.selected');
      if (sel) sel.scrollIntoView({ block: 'nearest' });
    } else if (e.key === 'ArrowUp' || e.key === 'k' || (isFs && e.key === 'ArrowLeft')) {
      e.preventDefault();
      stepFilteredStock(-1);
      const sel = document.querySelector('tbody tr.selected');
      if (sel) sel.scrollIntoView({ block: 'nearest' });
    }
  }
});

function updateStrategyBadge() {
  const badge = document.getElementById('strategy_mode_badge');
  const btnT1Pyr = document.getElementById('btn_strat_t1_pyramid');
  const btnT1Del = document.getElementById('btn_strat_t1_delayed');
  const btnT23 = document.getElementById('btn_strat_t23');
  const btnOpt = document.getElementById('btn_strat_optimal');
  
  [btnT1Pyr, btnT1Del, btnT23, btnOpt].forEach(b => { if (b) b.classList.remove('active-strat'); });

  const mode = stratConfig.t1_mode;
  const t1 = stratConfig.use_trade1;
  const ml = stratConfig.use_multileg;
  const pyr = stratConfig.use_pyramid;
  const st = stratConfig.use_ml_stop;
  const cl = stratConfig.use_ml_climax;
  const mml = stratConfig.use_multileg_ml;

  if (mode === 'delayed' && t1 && ml && pyr && mml) {
    badge.textContent = '⚡ AI-Optimal (+0.82R / Multi-Leg)';
    badge.style.color = '#38bdf8';
    badge.style.borderColor = '#0284c7';
    badge.style.background = '#0c2340';
    if (btnOpt) btnOpt.classList.add('active-strat');
  } else if (mode === 'delayed' && t1 && pyr && !ml) {
    badge.textContent = '🔥 T1 Delayed + Pyramid (+1.51R EV · Max DD -25.9R)';
    badge.style.color = '#34d399';
    badge.style.borderColor = '#059669';
    badge.style.background = '#064e3b';
    if (btnT1Pyr) btnT1Pyr.classList.add('active-strat');
  } else if (mode === 'delayed' && t1 && !pyr && !ml) {
    badge.textContent = '🛡️ T1 Delayed Std (+1.14R EV · Max DD -16.9R)';
    badge.style.color = '#38bdf8';
    badge.style.borderColor = '#0284c7';
    badge.style.background = '#0c2340';
    if (btnT1Del) btnT1Del.classList.add('active-strat');
  } else if (!t1 && ml) {
    badge.textContent = '♻️ Trade 2 & 3 Only (+0.44R EV · +377.6R P&L)';
    badge.style.color = '#a855f7';
    badge.style.borderColor = '#7e22ce';
    badge.style.background = '#241238';
    if (btnT23) btnT23.classList.add('active-strat');
  } else {
    badge.textContent = 'Custom Execution';
    badge.style.color = '#e2e8f0';
    badge.style.borderColor = '#64748b';
    badge.style.background = '#1e293b';
  }
}

function onStrategyConfigChange() {
  const modeEl = document.getElementById('cfg_t1_mode');
  if (modeEl) stratConfig.t1_mode = modeEl.value;
  stratConfig.use_trade1 = document.getElementById('cfg_trade1').checked;
  stratConfig.use_pyramid = document.getElementById('cfg_pyramid').checked;
  stratConfig.use_ml_climax = document.getElementById('cfg_ml_climax').checked;
  stratConfig.use_ml_stop = document.getElementById('cfg_ml_stop').checked;
  stratConfig.use_multileg = document.getElementById('cfg_multileg').checked;
  stratConfig.use_multileg_ml = document.getElementById('cfg_multileg_ml').checked;

  const cPctEl = document.getElementById('cfg_climax_pct');
  if (cPctEl) stratConfig.climax_partial_pct = parseFloat(cPctEl.value) || 0.50;
  const cHurdleEl = document.getElementById('cfg_climax_hurdle');
  if (cHurdleEl) stratConfig.climax_r_hurdle = parseFloat(cHurdleEl.value) || 3.0;

  // Prevent both Trade 1 and Multi-Leg from being unchecked
  if (!stratConfig.use_trade1 && !stratConfig.use_multileg) {
    stratConfig.use_multileg = true;
    document.getElementById('cfg_multileg').checked = true;
  }

  const mlFilterApplicable = stratConfig.use_multileg || stratConfig.t1_mode === 'delayed';
  document.getElementById('cfg_multileg_ml').disabled = !mlFilterApplicable;
  document.getElementById('cfg_multileg_ml_container').style.opacity = mlFilterApplicable ? '1.0' : '0.4';

  document.getElementById('cfg_pyramid').disabled = !stratConfig.use_trade1;
  document.getElementById('cfg_pyramid_container').style.opacity = stratConfig.use_trade1 ? '1.0' : '0.4';
  document.getElementById('cfg_ml_climax').disabled = !stratConfig.use_trade1;
  document.getElementById('cfg_ml_climax_container').style.opacity = stratConfig.use_trade1 ? '1.0' : '0.4';
  document.getElementById('cfg_ml_stop').disabled = !stratConfig.use_trade1;
  document.getElementById('cfg_ml_stop_container').style.opacity = stratConfig.use_trade1 ? '1.0' : '0.4';

  const climaxActive = stratConfig.use_trade1 && stratConfig.use_ml_climax;
  const cPctCont = document.getElementById('cfg_climax_pct_container');
  if (cPctCont) {
    document.getElementById('cfg_climax_pct').disabled = !climaxActive;
    cPctCont.style.opacity = climaxActive ? '1.0' : '0.4';
  }
  const hurdleActive = stratConfig.use_trade1 && (stratConfig.use_ml_climax || stratConfig.use_ml_stop);
  const cHurdleCont = document.getElementById('cfg_climax_hurdle_container');
  if (cHurdleCont) {
    document.getElementById('cfg_climax_hurdle').disabled = !hurdleActive;
    cHurdleCont.style.opacity = hurdleActive ? '1.0' : '0.4';
  }

  updateStrategyBadge();
  fetchEvents();
  if (selectedSym && selectedDate) {
    loadChartBySymDate(selectedSym, selectedDate);
  }
}

function setStrategyPreset(preset) {
  if (preset === 't1_delayed') {
    document.getElementById('cfg_t1_mode').value = 'delayed';
    document.getElementById('cfg_trade1').checked = true;
    document.getElementById('cfg_pyramid').checked = false;
    document.getElementById('cfg_ml_climax').checked = false;
    document.getElementById('cfg_ml_stop').checked = true;
    document.getElementById('cfg_multileg').checked = false;
    document.getElementById('cfg_multileg_ml').checked = true;
  } else if (preset === 't1_pyramid') {
    document.getElementById('cfg_t1_mode').value = 'delayed';
    document.getElementById('cfg_trade1').checked = true;
    document.getElementById('cfg_pyramid').checked = true;
    document.getElementById('cfg_ml_climax').checked = false;
    document.getElementById('cfg_ml_stop').checked = true;
    document.getElementById('cfg_multileg').checked = false;
    document.getElementById('cfg_multileg_ml').checked = true;
  } else if (preset === 't23_only') {
    document.getElementById('cfg_trade1').checked = false;
    document.getElementById('cfg_pyramid').checked = false;
    document.getElementById('cfg_ml_climax').checked = false;
    document.getElementById('cfg_ml_stop').checked = false;
    document.getElementById('cfg_multileg').checked = true;
    document.getElementById('cfg_multileg_ml').checked = true;
  } else if (preset === 'ai_optimal') {
    document.getElementById('cfg_t1_mode').value = 'delayed';
    document.getElementById('cfg_trade1').checked = true;
    document.getElementById('cfg_pyramid').checked = true;
    document.getElementById('cfg_ml_climax').checked = true;
    document.getElementById('cfg_ml_stop').checked = true;
    document.getElementById('cfg_multileg').checked = true;
    document.getElementById('cfg_multileg_ml').checked = true;
  }
  onStrategyConfigChange();
}

let sortCol = 'date', sortAsc = false;

function loadChartBySymDate(sym, dt) {
  const ev = filteredEvents.find(e => e.symbol === sym && e.date === dt) || { symbol: sym, date: dt, subtype: 'ep' };
  loadChart(ev);
}

function onSliderMove(days) {
    document.getElementById('epDaysValBadge').textContent = 'Day ' + days;
    if (!selectedSym || !selectedDate) return;
    
    document.getElementById('ai_v2_50').textContent = '...';
    document.getElementById('ai_v2_100').textContent = '...';
    document.getElementById('ai_v2_150').textContent = '...';
    document.getElementById('ai_v2_200').textContent = '...';
    if (document.getElementById('ai_v2_mfe')) document.getElementById('ai_v2_mfe').textContent = '...';
    if (document.getElementById('ai_v2_mae')) document.getElementById('ai_v2_mae').textContent = '...';
    if (document.getElementById('ai_v2_seq')) document.getElementById('ai_v2_seq').textContent = '...';
    if (document.getElementById('ai_v2_barrier')) document.getElementById('ai_v2_barrier').textContent = '...';
    
    const offset = parseInt(days) - 1;
    
    fetch(`/api/ml_rolling?symbol=${selectedSym}&event_date=${selectedDate}&days_forward=${offset}`)
    .then(r => r.json())
    .then(data => {
        if (data.error && !data.probs) {
            document.getElementById('ai_v2_50').textContent = 'N/A';
            document.getElementById('ai_v2_100').textContent = 'N/A';
            document.getElementById('ai_v2_150').textContent = 'N/A';
            document.getElementById('ai_v2_200').textContent = 'N/A';
            if (document.getElementById('ai_v2_mfe')) document.getElementById('ai_v2_mfe').textContent = 'N/A';
            if (document.getElementById('ai_v2_mae')) document.getElementById('ai_v2_mae').textContent = 'N/A';
            if (document.getElementById('ai_v2_seq')) document.getElementById('ai_v2_seq').textContent = 'N/A';
            if (document.getElementById('ai_v2_barrier')) document.getElementById('ai_v2_barrier').textContent = 'N/A';
            return;
        }
        if (data.probs) {
            const isStopped = data.is_stopped || (data.probs && data.probs.is_stopped_out);
            const badge = document.getElementById('epDaysValBadge');
            if (badge) {
                if (isStopped) {
                    badge.innerHTML = `Day ${days} <span style="background:#ef4444; color:#fff; padding:1px 5px; border-radius:4px; font-size:9px; margin-left:4px; font-weight:bold;">STOPPED</span>`;
                } else {
                    badge.innerHTML = `Day ${days}`;
                }
            }
            const formatProb = (p) => p >= 1.0 ? '<span style="color:#10b981; font-weight:800;">MET ✓</span>' : (p * 100).toFixed(1) + '%';
            document.getElementById('ai_v2_50').innerHTML = formatProb(data.probs.prob_50);
            document.getElementById('ai_v2_100').innerHTML = formatProb(data.probs.prob_100);
            document.getElementById('ai_v2_150').innerHTML = formatProb(data.probs.prob_150);
            document.getElementById('ai_v2_200').innerHTML = formatProb(data.probs.prob_200);
            
            if (data.probs.forward_mfe_20d != null) {
                const mfeStr = `+${Number(data.probs.forward_mfe_20d).toFixed(1)}%`;
                if (document.getElementById('ai_v2_mfe')) document.getElementById('ai_v2_mfe').textContent = mfeStr;
                if (document.getElementById('v2_mfe_20d_val')) document.getElementById('v2_mfe_20d_val').textContent = mfeStr;
            }
            if (data.probs.forward_mae_20d != null) {
                const maeStr = `-${Math.abs(Number(data.probs.forward_mae_20d)).toFixed(1)}%`;
                if (document.getElementById('ai_v2_mae')) document.getElementById('ai_v2_mae').textContent = maeStr;
                if (document.getElementById('v2_mae_20d_val')) document.getElementById('v2_mae_20d_val').textContent = maeStr;
            }
            if (data.probs.prob_mfe_first != null) {
                const p = Number(data.probs.prob_mfe_first);
                const isMfe = p >= 0.50;
                const winPct = isMfe ? (p * 100).toFixed(1) : ((1 - p) * 100).toFixed(1);
                const seqText = isMfe ? `MFE First (${winPct}%)` : `MAE First (${winPct}%)`;
                const seqColor = isMfe ? '#10b981' : '#f59e0b';
                const html = `<span style="color:${seqColor}; font-weight:700;">${seqText}</span>`;
                if (document.getElementById('ai_v2_seq')) document.getElementById('ai_v2_seq').innerHTML = html;
                if (document.getElementById('v2_seq_20d_val')) document.getElementById('v2_seq_20d_val').innerHTML = html;
            }
            if (data.probs.prob_barrier_2r != null) {
                const pb = Number(data.probs.prob_barrier_2r);
                const pbPct = (pb * 100).toFixed(1) + '%';
                const isHigh = pb >= 0.25;
                const color = isHigh ? '#34d399' : (pb >= 0.15 ? '#38bdf8' : '#94a3b8');
                const badge = isHigh ? ' <span style="font-size:9.5px; background:rgba(16,185,129,0.2); border:1px solid #10b981; border-radius:3px; padding:1px 4px; color:#34d399; font-weight:700;">HIGH EDGE</span>' : '';
                const html = `<span style="color:${color}; font-weight:700;">${pbPct}${badge}</span>`;
                if (document.getElementById('ai_v2_barrier')) document.getElementById('ai_v2_barrier').innerHTML = html;
                if (document.getElementById('v2_barrier_20d_val')) document.getElementById('v2_barrier_20d_val').innerHTML = html;
            }

            if (data.probs.prob_reentry != null && data.probs.prob_reentry > 0.40) {
                document.getElementById('ai_reentry').style.display = 'block';
                let reProb = (data.probs.prob_reentry * 100).toFixed(1) + '%';
                if (data.probs.prob_reentry > 0.60) { reProb += ' (BUY TRIGGER)'; }
                document.getElementById('ai_reentry_val').textContent = reProb;
                document.getElementById('ai_adv_warnings').style.display = 'block';
            } else {
                document.getElementById('ai_reentry').style.display = 'none';
            }
            
            if (data.probs.prob_exhaustion != null) {
                document.getElementById('ai_exhaustion').style.display = 'block';
                let exhProb = (data.probs.prob_exhaustion * 100).toFixed(1) + '%';
                if (data.probs.prob_exhaustion > 0.70) { exhProb += ' (SELL TRIGGER)'; }
                document.getElementById('ai_exh_val').textContent = exhProb;
                document.getElementById('ai_adv_warnings').style.display = 'block';
            } else {
                document.getElementById('ai_exhaustion').style.display = 'none';
            }
        }
    }).catch(e => console.error(e));
}

let chart = null, candleSeries = null, volSeries = null, volMa20Series = null, ema10Series = null, ema20Series = null, sma50Series = null;
let larssonFastSeries = null, larssonSlowSeries = null;
let currentPreset = 'pinnacle';
let activePriceLines = [];

let activeBoosters = {
  veto_headwind: false,
  win_sectors: false,
  tailwind: false,
  '48h': false,
  elite_close: false,
  held_5d: false,
  no_prev_gap: false,
  rs90: true
};

const INSIGHT_PRESETS = {
  all: {
    title: '💡 Institutional Playbook Baseline',
    badge: '8,217 Historical EP Events (2020–2026)',
    text: 'Baseline view of all detected Episodic Pivots across the active universe. Without institutional quality filtering, half of all gappers become churn faders or dilution traps. Select any playbook preset above to see how institutional accumulation dynamics separate market leaders.',
    action: 'Wait for Day 1 close in top 35% of daily range (ClosePos ≥ 0.65) and 48-hour upper-body absorption before committing capital.'
  },
  pinnacle: {
    title: '💎 Pinnacle Elite Quality (Best Quality Events Only)',
    badge: 'Winning Sectors + Tailwind (≥50th) + ClosePos ≥ 0.65 + RVOL ≥ 2.5x + Gap ≥ 5%',
    text: 'The apex institutional setup. Backtested across 10 years: Delayed Breakout + Day 5 Pyramiding achieves +1.51 R EV, 39.5% win rate, 2.99 Profit Factor, and cuts Max Drawdown to -25.9 R (62% lower than Day 1 Close). Adding the 48H absorption booster yields +1.56 R EV and 3.06 PF.',
    action: 'Primary Execution: Place stop-buy at Day 1 High on Days 2–5 with stop at digestion shelf low. Add +50% size on Day 5 when V2 conviction holds (prob_50 ≥ 0.20). Trail using 50 SMA baseline. Look for Trade 2 & 3 continuations on subsequent consolidations.'
  },
  emerging: {
    title: '🌟 Emerging Leaders (Velocity Surge & Power Clusters)',
    badge: 'Group Momentum ≥ 65th Pctile + 48H Absorbed + RVOL ≥ 2.5x + ClosePos ≥ 0.65',
    text: 'Identifies fresh breakout stocks belonging to emerging sector and theme leadership. Captures sudden thematic inflections (Velocity Surges) and multi-timeframe secular capital inflows (Power Clusters) with 0% headwind drag.',
    action: 'Enter on Day 1 close or Day 2 open. Scale position aggressively upon break of Day 1 High. Trail remainder along rising 20 EMA.'
  },
  sweet_spot: {
    title: '⭐ Institutional Sweet Spot (The "Holy Grail" Filter)',
    badge: '48H Held + ClosePos ≥ 0.65 + RVOL ≥ 3.0x + Gap ≥ 6%',
    text: 'When institutions aggressively accumulate an unexpected earnings or fundamental surprise, supply vanishes. Enforcing an elite Day 1 close near highs (≥0.65) and 48-hour absorption holding the upper body reduces the Gap & Crap trap rate from 47.8% down to 17.2%, while the 20D win rate climbs to ~75%.',
    action: 'Day 1: Buy Opening Range High (ORH) breakout with stop at Day 1 low. Days 2–5: If missed, buy the high-tight flag breakout as it tests the rising 10/20 EMA.'
  },
  compounders: {
    title: '🚀 Multi-Quarter Leaders & Secular Compounders',
    badge: 'Top Tech / Semis / Nuclear / Biotech + 48H Held',
    text: 'Institutions cannot build a full multi-billion-dollar position in 1 session without bidding up the market. In secular high-margin themes (Semiconductors, Hardware, Nuclear, Quantum, Biotech), Post-Earnings Announcement Drift (PEAD) persists for 1 to 3 quarters. 53.9% of these events double (+100%+ peak gain) and 26.9% triple.',
    action: 'Do not sell into early chop. Sell 1/3 at +20% to +25% de-risking target, then trail the remainder using the rising 20 EMA or Larsson Line.'
  },
  traps: {
    title: '⚠️ Toxic "Gap & Crap" Dilution & Trap Profile',
    badge: '48H Violated (>50% Body Lost) OR ClosePos < 0.50',
    text: 'In low-quality small caps, biotechs, or heavily indebted retail favorites, management uses gap liquidity to issue At-The-Market (ATM) secondary offerings or debt warrants within 24–72 hours. When a stock gives up more than 50% of its Day 1 candle, 78.9% collapse into full traps and 75.6% breach the Day 1 low within 5 sessions.',
    action: 'Strictly avoid long entries. If holding overnight, cut immediately upon breach of Day 1 low. Excellent candidate universe for failed-breakout shorting strategies.'
  },
  turnaround: {
    title: '🔄 Neglected Base Turnaround Inflections',
    badge: '6M Neglect ≤ -15% + RVOL ≥ 4.0x + ClosePos ≥ 0.70',
    text: 'Stocks that have suffered prolonged multi-month neglect (down -15% to -50% over prior 6 months) often have short interest and low institutional ownership. A massive blowout quarter on 4x+ RVOL forces rapid short covering and creates multi-quarter stage-1 base breakouts (e.g. historical multi-baggers like ANF, SMCI).',
    action: 'Buy the primary pivot breakout. Because these emerge from deeply oversold bases, initial momentum runs are sharp; trail tightly under each 3-day swing low.'
  },
  high_beta: {
    title: '⚡ High-Beta Momentum (Crypto Miners, Quantum, Semis)',
    badge: 'Momentum Beta Themes + RVOL ≥ 3.5x',
    text: 'Extreme momentum sectors exhibit explosive 5-to-10 day thrusts with maximum favorable excursions (MFE) often exceeding +200% to +400%. High institutional participation combined with retail FOMO triggers rapid momentum squeezes.',
    action: 'Aggressively add when Day 2 breaks Day 1 High. Take partial profits into parabolic Day 3–5 thrusts (+30% to +50%), moving initial stop to breakeven.'
  },
  sweet_spot_failures: {
    title: '❌ Institutional Sweet Spot Failures (Passed Criteria but Failed)',
    badge: 'Pedigree Passed → Failed to Trend (~21% of Sweet Spot)',
    text: 'These events met the complete institutional criteria on Day 1–2 (Held 48h range, ClosePos ≥ 0.65, RVOL ≥ 3.0x, Gap ≥ 6%), but still collapsed or breached the Day 1 low within 5–20 sessions. Common causes: broad market index distribution/correction on Day 3–5, unexpected secondary shelf offerings, or high overhead supply from a multi-year bear market.',
    action: 'Study these failure charts closely. Notice how quickly price rolls over and breaks the Day 1 Low. Rule: Always honor the Day 1 Low stop loss—never average down or hope.'
  },
  idiosyncratic: {
    title: '🎯 Idiosyncratic Alpha (Mega-Catalysts in Lagging Groups)',
    badge: 'Headwind Sectors + RVOL ≥ 6.0x + DVol ≥ $75M + ClosePos ≥ 0.80 + 48H Held',
    text: 'Identifies rare single-stock explosive catalysts (FDA approvals, sole defense awards, proprietary buyouts) that possess enough raw institutional demand to overcome broader sector apathy. Across 10 years, these 114 setups achieved a 54.4% win rate, +3.73 R EV, and a tiny 5.3% trap rate.',
    action: 'Trade at 0.50 R half-heat risk. Enter Day 1 close with Day 1 Low stop. Strictly forbid secondary breakout adds until sector/theme crosses above the 40th percentile.'
  },
  conservative: {
    title: '🛡️ Conservative Swing (Delayed Breakout Confirmation)',
    badge: 'Strong Day 1 Close (≥0.65) + RVOL ≥ 2.5x + Day 1 High Breakout on Days 2–5',
    text: 'Rather than buying Day 1 close into potential overnight reversal risk, conservative swing traders wait for Day 1 High breakout confirmation on Days 2–5. If price violates Day 1 Low before breaking out, the setup is cancelled with zero capital risked. Across 10 years, this filters out 992 immediate Day 2 gap-down collapses and lifts win rate from 32.4% to 36.2%.',
    action: 'Place a stop-buy order at Day 1 High. Cancel order immediately if Day 1 Low is breached. Hard stop is placed at Day 1 Low, trailing along 50 SMA / Larsson Line.'
  }
};

function openHandbook() {
  document.getElementById('handbook_modal').classList.add('active');
}
function closeHandbook(e) {
  document.getElementById('handbook_modal').classList.remove('active');
}

function openGroupStocksModal(name, kind) {
  if (!name || name === 'General' || name === 'Unknown') return;
  document.getElementById('gs_title').textContent = `📊 ${name} (${kind.toUpperCase()}) — Stock Leaderboard`;
  document.getElementById('gs_badge').textContent = 'Loading...';
  document.getElementById('gs_body').innerHTML = '<div style="text-align:center; padding:30px; color:var(--muted);">Fetching constituent stocks and performance...</div>';
  document.getElementById('group_stocks_modal').classList.add('active');

  fetch(`/api/group_stocks?group=${encodeURIComponent(name)}&kind=${kind}`)
    .then(r => r.json())
    .then(data => {
      if (!data || !data.stocks) {
        document.getElementById('gs_body').innerHTML = `<div style="padding:20px; color:var(--red);">No stocks found for ${name}.</div>`;
        return;
      }
      document.getElementById('gs_badge').textContent = `${data.count} Stocks`;
      const info = data.info || {};
      const scoreCol = (info.score || 50) >= 80 ? '#10b981' : ((info.score || 50) >= 65 ? '#3b82f6' : '#f59e0b');

      document.getElementById('gs_body').innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; border-bottom:1px solid #232d42; padding-bottom:10px;">
          <div>
            <div style="font-size:14px; font-weight:700; color:#fff;">${name}</div>
            <div style="font-size:11px; color:#94a3b8;">${kind.toUpperCase()} · Score: <b style="color:${scoreCol};">${info.score || '·'}</b> · ${info.primary_archetype || ''}</div>
          </div>
          <div style="font-size:11px; color:var(--muted);">
            Ranked by 1-week momentum. Click any stock to filter & load EP.
          </div>
        </div>

        <table style="width:100%; border-collapse:collapse; font-size:11.5px;">
          <thead>
            <tr style="background:#11151f; color:var(--muted); font-size:10.5px; border-bottom:1px solid var(--border);">
              <th style="padding:6px 8px; text-align:left;">#</th>
              <th style="padding:6px 8px; text-align:left;">Symbol</th>
              <th style="padding:6px 8px; text-align:right;">Price</th>
              <th style="padding:6px 8px; text-align:right;">D1 %</th>
              <th style="padding:6px 8px; text-align:right;">1W %</th>
              <th style="padding:6px 8px; text-align:right;">1M %</th>
              <th style="padding:6px 8px; text-align:right;">3M %</th>
              <th style="padding:6px 8px; text-align:right;">YTD %</th>
              <th style="padding:6px 8px; text-align:center;">EP Activity</th>
              <th style="padding:6px 8px; text-align:center;">Action</th>
            </tr>
          </thead>
          <tbody>
            ${data.stocks.map((s, idx) => {
              const c1w = s.w1 != null && s.w1 >= 0 ? 'var(--green)' : 'var(--red)';
              const cm1 = s.m1 != null && s.m1 >= 0 ? 'var(--green)' : 'var(--red)';
              const cytd = s.ytd != null && s.ytd >= 0 ? 'var(--gold)' : '#cbd5e1';
              const epBadge = s.ep_count > 0 ? `<span class="badge" style="background:#047857; color:#6ee7b7; font-size:9.5px;">${s.ep_count} EPs</span>` : `<span style="color:var(--muted);">-</span>`;
              return `<tr style="border-bottom:1px solid #1a202c; cursor:pointer;" onclick="selectStockFromModal('${s.symbol}')">
                <td style="padding:6px 8px; text-align:left; color:var(--muted);">${idx + 1}</td>
                <td style="padding:6px 8px; text-align:left; font-weight:700; color:#fff;">${s.symbol}</td>
                <td style="padding:6px 8px; text-align:right; color:#cbd5e1;">${s.price != null ? '$' + s.price.toFixed(2) : '·'}</td>
                <td style="padding:6px 8px; text-align:right; color:${s.d1 != null && s.d1 >= 0 ? 'var(--green)' : 'var(--red)'};">${s.d1 != null ? (s.d1 >= 0 ? '+' : '') + s.d1.toFixed(1) + '%' : '·'}</td>
                <td style="padding:6px 8px; text-align:right; font-weight:700; color:${c1w};">${s.w1 != null ? (s.w1 >= 0 ? '+' : '') + s.w1.toFixed(1) + '%' : '·'}</td>
                <td style="padding:6px 8px; text-align:right; color:${cm1};">${s.m1 != null ? (s.m1 >= 0 ? '+' : '') + s.m1.toFixed(1) + '%' : '·'}</td>
                <td style="padding:6px 8px; text-align:right; color:${s.m3 != null && s.m3 >= 0 ? 'var(--green)' : 'var(--red)'};">${s.m3 != null ? (s.m3 >= 0 ? '+' : '') + s.m3.toFixed(1) + '%' : '·'}</td>
                <td style="padding:6px 8px; text-align:right; font-weight:700; color:${cytd};">${s.ytd != null ? (s.ytd >= 0 ? '+' : '') + s.ytd.toFixed(1) + '%' : '·'}</td>
                <td style="padding:6px 8px; text-align:center;">${epBadge}</td>
                <td style="padding:6px 8px; text-align:center;"><button class="btn-refresh" style="padding:2px 8px; font-size:10px;" onclick="event.stopPropagation(); selectStockFromModal('${s.symbol}')">Load 📈</button></td>
              </tr>`;
            }).join('')}
          </tbody>
        </table>
      `;
    })
    .catch(e => {
      document.getElementById('gs_body').innerHTML = `<div style="padding:20px; color:var(--red);">Error loading stocks: ${e.message}</div>`;
    });
}

function closeGroupStocks(e) {
  if (e && e.target && e.target.id !== 'group_stocks_modal' && !e.target.classList.contains('modal-close')) return;
  document.getElementById('group_stocks_modal').classList.remove('active');
}

function selectStockFromModal(sym) {
  closeGroupStocks();
  document.getElementById('f_search').value = sym;
  fetchEvents();
}

document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    closeHandbook();
    closeGroupStocks();
    closeEnlargedStockListModal();
  }
});

function toggleBooster(key) {
  activeBoosters[key] = !activeBoosters[key];
  const el = document.getElementById('b_' + key);
  if (el) el.classList.toggle('active', activeBoosters[key]);
  if (key === 'no_prev_gap' && document.getElementById('f_prev_gap')) {
    document.getElementById('f_prev_gap').value = activeBoosters[key] ? 'no_gap' : '';
  }
  if (key === 'rs90' && document.getElementById('f_rs')) {
    document.getElementById('f_rs').value = activeBoosters[key] ? 'rs90_posture' : '';
  }
  fetchEvents();
}

function resetBoosters() {
  for (let k in activeBoosters) {
    activeBoosters[k] = false;
    const el = document.getElementById('b_' + k);
    if (el) el.classList.remove('active');
  }
  if (document.getElementById('f_prev_gap')) document.getElementById('f_prev_gap').value = '';
  if (document.getElementById('f_calendar')) document.getElementById('f_calendar').value = '';
  if (document.getElementById('f_rs')) document.getElementById('f_rs').value = '';
  fetchEvents();
}

function setPreset(p) {
  currentPreset = p;
  document.querySelectorAll('.preset-btn').forEach(b => {
    b.classList.toggle('active', b.getAttribute('onclick').includes(p));
  });

  document.getElementById('f_outcome').value = '';
  document.getElementById('f_milestone').value = '';
  document.getElementById('f_sector').value = '';
  document.getElementById('f_theme').value = '';
  document.getElementById('f_retrace').value = '';
  document.getElementById('f_cpos').value = '';
  document.getElementById('f_subtype').value = '';
  document.getElementById('f_year').value = '';
  document.getElementById('f_search').value = '';
  if (document.getElementById('f_prev_gap')) document.getElementById('f_prev_gap').value = '';
  if (document.getElementById('f_calendar')) document.getElementById('f_calendar').value = '';
  if (document.getElementById('f_recent_days')) {
    document.getElementById('f_recent_days').value = '';
    const cEl = document.getElementById('f_recent_days_custom');
    if (cEl) { cEl.value = ''; cEl.style.display = 'none'; }
  }

  if (p === 'all') {
    if (document.getElementById('f_rs')) document.getElementById('f_rs').value = '';
    activeBoosters.rs90 = false;
    const elRs = document.getElementById('b_rs90');
    if (elRs) elRs.classList.remove('active');
  } else if (p === 'pinnacle') {
    if (document.getElementById('f_rs')) document.getElementById('f_rs').value = 'rs90_posture';
    activeBoosters.rs90 = true;
    const elRs = document.getElementById('b_rs90');
    if (elRs) elRs.classList.add('active');
  }

  fetchEvents();
}

function initChart() {
  if (typeof LightweightCharts === 'undefined') {
    setTimeout(initChart, 200);
    return;
  }
  if (chart) return;
  const container = document.getElementById('chart-container');
  Array.from(container.querySelectorAll('.tv-lightweight-charts')).forEach(el => el.remove());
  chart = LightweightCharts.createChart(container, {
    layout: { background: { color: '#0c0f16' }, textColor: '#94a3b8' },
    grid: { vertLines: { color: '#171b26' }, horzLines: { color: '#171b26' } },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: { borderColor: '#232936', scaleMargins: { top: 0.08, bottom: 0.25 } },
    timeScale: { borderColor: '#232936', timeVisible: true, visible: true },
  });
  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981', downColor: '#ef4444', borderVisible: false,
    wickUpColor: '#10b981', wickDownColor: '#ef4444'
  });
  volSeries = chart.addHistogramSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: 'volume',
    priceLineVisible: false,
    lastValueVisible: false
  });
  volMa20Series = chart.addLineSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: 'volume',
    color: '#38bdf8',
    lineWidth: 1.5,
    title: 'Vol 20 MA',
    priceLineVisible: false,
    lastValueVisible: false
  });
  chart.priceScale('volume').applyOptions({
    scaleMargins: { top: 0.82, bottom: 0.0 }
  });
  larssonFastSeries = chart.addLineSeries({
    lineWidth: 1,
    color: 'rgba(250, 204, 21, 0.001)',
    title: 'Larsson Fast',
    priceLineVisible: false,
    lastValueVisible: true,
    crosshairMarkerVisible: false
  });
  larssonSlowSeries = chart.addLineSeries({
    lineWidth: 1,
    color: 'rgba(56, 189, 248, 0.001)',
    title: 'Larsson Slow',
    priceLineVisible: false,
    lastValueVisible: true,
    crosshairMarkerVisible: false
  });
  ema10Series = chart.addLineSeries({ color: '#f97316', lineWidth: 1, title: '10 EMA', priceLineVisible: false });
  ema20Series = chart.addLineSeries({ color: '#3b82f6', lineWidth: 1, title: '20 EMA', priceLineVisible: false });
  sma50Series = chart.addLineSeries({ color: '#8b5cf6', lineWidth: 1, title: '50 SMA', priceLineVisible: false });

  if (window.ResizeObserver) {
    const ro = new ResizeObserver(entries => {
      if (!entries || !entries.length) return;
      const { width, height } = entries[0].contentRect;
      if (width > 0 && height > 0) {
        chart.applyOptions({ width: Math.floor(width), height: Math.floor(height) });
        renderAllDrawings();
        scheduleLarssonRender();
      }
    });
    ro.observe(container);
  } else {
    window.addEventListener('resize', () => {
      chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
      renderAllDrawings();
      scheduleLarssonRender();
    });
  }

  container.addEventListener('wheel', () => scheduleLarssonRender(), { passive: true });
  container.addEventListener('touchmove', () => scheduleLarssonRender(), { passive: true });
  container.addEventListener('mousemove', (e) => {
    if (e.buttons > 0) scheduleLarssonRender();
  });
  container.addEventListener('mouseup', () => scheduleLarssonRender());

  const canvas = document.getElementById('draw_canvas');
  if (canvas) {
    canvas.addEventListener('mousedown', onCanvasMouseDown);
    canvas.addEventListener('mousemove', onCanvasMouseMove);
  }
  chart.timeScale().subscribeVisibleLogicalRangeChange(() => {
    renderAllDrawings();
    scheduleLarssonRender();
  });
  chart.timeScale().subscribeVisibleTimeRangeChange(() => {
    scheduleLarssonRender();
  });
  chart.subscribeCrosshairMove(onChartCrosshairMove);
}

let _larssonRaf = null;
function scheduleLarssonRender() {
  if (_larssonRaf) cancelAnimationFrame(_larssonRaf);
  _larssonRaf = requestAnimationFrame(() => {
    _larssonRaf = null;
    renderLarssonRibbon();
  });
}

function updateNativeLarssonSeries(larssonData) {
  if (!larssonFastSeries || !larssonSlowSeries) return;
  const isEnabled = document.getElementById('chk_settings_larsson') ? document.getElementById('chk_settings_larsson').checked : (document.getElementById('chk_larsson') ? document.getElementById('chk_larsson').checked : true);
  if (!isEnabled || !larssonData || !larssonData.length) {
    larssonFastSeries.setData([]);
    larssonSlowSeries.setData([]);
    return;
  }
  const fastData = [];
  const slowData = [];
  for (let i = 0; i < larssonData.length; i++) {
    const item = larssonData[i];
    if (item.fast != null) {
      fastData.push({ time: item.time, value: item.fast });
    }
    if (item.slow != null) {
      slowData.push({ time: item.time, value: item.slow });
    }
  }
  larssonFastSeries.setData(fastData);
  larssonSlowSeries.setData(slowData);
}

function renderLarssonRibbon(larssonData) {
  if (larssonData) {
    window._lastLarssonData = larssonData;
  } else {
    larssonData = window._lastLarssonData;
  }
  const group = document.getElementById('larsson_ribbon_group');
  if (!group) return;
  const isEnabled = document.getElementById('chk_settings_larsson') ? document.getElementById('chk_settings_larsson').checked : (document.getElementById('chk_larsson') ? document.getElementById('chk_larsson').checked : true);
  if (!isEnabled || !larssonData || !larssonData.length || !chart || !candleSeries) {
    group.innerHTML = '';
    return;
  }

  const container = document.getElementById('chart-container');
  const svg = document.getElementById('larsson_ribbon_svg');
  if (svg && container) {
    svg.setAttribute('width', container.clientWidth);
    svg.setAttribute('height', container.clientHeight);
    svg.style.width = container.clientWidth + 'px';
    svg.style.height = container.clientHeight + 'px';
  }

  const logicalRange = chart.timeScale().getVisibleLogicalRange();
  const fromIdx = logicalRange ? Math.max(0, Math.floor(logicalRange.from) - 8) : 0;
  const toIdx = logicalRange ? Math.min(larssonData.length - 1, Math.ceil(logicalRange.to) + 8) : larssonData.length - 1;

  let segments = [];
  let currentSeg = null;

  for (let i = fromIdx; i <= toIdx; i++) {
    const item = larssonData[i];
    if (!item || item.fast == null || item.slow == null) {
      if (currentSeg && currentSeg.pts.length >= 2) segments.push(currentSeg);
      currentSeg = null;
      continue;
    }
    const x = chart.timeScale().timeToCoordinate(item.time);
    const yFast = candleSeries.priceToCoordinate(item.fast);
    const ySlow = candleSeries.priceToCoordinate(item.slow);
    if (x == null || yFast == null || ySlow == null) continue;

    const pt = { x, yFast, ySlow, state: item.state };

    if (!currentSeg) {
      currentSeg = { state: item.state, pts: [pt] };
    } else if (currentSeg.state === item.state) {
      currentSeg.pts.push(pt);
    } else {
      currentSeg.pts.push(pt);
      if (currentSeg.pts.length >= 2) segments.push(currentSeg);
      const prevPt = currentSeg.pts[currentSeg.pts.length - 2];
      currentSeg = { state: item.state, pts: [prevPt, pt] };
    }
  }
  if (currentSeg && currentSeg.pts.length >= 2) {
    segments.push(currentSeg);
  }

  const styleConfig = {
    yellow: { fill: 'rgba(250, 204, 21, 0.35)', strokeFast: '#facc15', strokeSlow: '#ca8a04', strokeWidth: '2.0' },
    blue:   { fill: 'rgba(56, 189, 248, 0.30)', strokeFast: '#38bdf8', strokeSlow: '#0284c7', strokeWidth: '2.0' },
    gray:   { fill: 'rgba(148, 163, 184, 0.20)', strokeFast: '#94a3b8', strokeSlow: '#64748b', strokeWidth: '1.5' }
  };

  let svgHtml = '';
  segments.forEach(seg => {
    const cfg = styleConfig[seg.state] || styleConfig.gray;
    const pts = seg.pts;
    if (pts.length < 2) return;

    let pathD = `M ${pts[0].x.toFixed(1)} ${pts[0].yFast.toFixed(1)}`;
    for (let j = 1; j < pts.length; j++) {
      pathD += ` L ${pts[j].x.toFixed(1)} ${pts[j].yFast.toFixed(1)}`;
    }
    pathD += ` L ${pts[pts.length - 1].x.toFixed(1)} ${pts[pts.length - 1].ySlow.toFixed(1)}`;
    for (let j = pts.length - 2; j >= 0; j--) {
      pathD += ` L ${pts[j].x.toFixed(1)} ${pts[j].ySlow.toFixed(1)}`;
    }
    pathD += ' Z';

    let fastLineD = `M ${pts[0].x.toFixed(1)} ${pts[0].yFast.toFixed(1)}`;
    let slowLineD = `M ${pts[0].x.toFixed(1)} ${pts[0].ySlow.toFixed(1)}`;
    for (let j = 1; j < pts.length; j++) {
      fastLineD += ` L ${pts[j].x.toFixed(1)} ${pts[j].yFast.toFixed(1)}`;
      slowLineD += ` L ${pts[j].x.toFixed(1)} ${pts[j].ySlow.toFixed(1)}`;
    }

    svgHtml += `<path d="${pathD}" fill="${cfg.fill}" />`;
    svgHtml += `<path d="${fastLineD}" fill="none" stroke="${cfg.strokeFast}" stroke-width="${cfg.strokeWidth}" stroke-linejoin="round" stroke-linecap="round" />`;
    svgHtml += `<path d="${slowLineD}" fill="none" stroke="${cfg.strokeSlow}" stroke-width="${cfg.strokeWidth}" stroke-linejoin="round" stroke-linecap="round" />`;
  });

  group.innerHTML = svgHtml;
}

function updateLarssonLegendValues(item) {
  const elFast = document.getElementById('larsson_val_fast');
  const elSlow = document.getElementById('larsson_val_slow');
  if (!elFast || !elSlow) return;
  if (!item && window._lastLarssonData && window._lastLarssonData.length) {
    for (let i = window._lastLarssonData.length - 1; i >= 0; i--) {
      if (window._lastLarssonData[i].fast != null && window._lastLarssonData[i].slow != null) {
        item = window._lastLarssonData[i];
        break;
      }
    }
  }
  if (item && item.fast != null && item.slow != null) {
    elFast.textContent = item.fast.toFixed(2);
    elSlow.textContent = item.slow.toFixed(2);
    if (item.state === 'yellow') {
      elFast.style.color = '#facc15';
      elSlow.style.color = '#facc15';
    } else if (item.state === 'blue') {
      elFast.style.color = '#38bdf8';
      elSlow.style.color = '#38bdf8';
    } else {
      elFast.style.color = '#94a3b8';
      elSlow.style.color = '#94a3b8';
    }
  } else {
    elFast.textContent = '—';
    elSlow.textContent = '—';
  }
}

function onChartCrosshairMove(param) {
  if (!param || !param.time) {
    window._lastHoverTime = null;
    updateLarssonLegendValues(null);
    updateExhaustionHover(null);
    updateAdnHover(null);
    return;
  }
  let timeStr = param.time;
  if (timeStr && typeof timeStr === 'object' && timeStr.year) {
    const mm = String(timeStr.month).padStart(2, '0');
    const dd = String(timeStr.day).padStart(2, '0');
    timeStr = `${timeStr.year}-${mm}-${dd}`;
  }
  window._lastHoverTime = timeStr;
  if (window._lastLarssonData && window._lastLarssonData.length) {
    const item = window._lastLarssonData.find(d => d.time === timeStr);
    updateLarssonLegendValues(item);
  } else {
    updateLarssonLegendValues(null);
  }
  updateExhaustionHover(timeStr);
  updateAdnHover(timeStr);
}

function updateAdnHover(timeStr) {
  const lbl = document.getElementById('lbl_hover_adr');
  const val = document.getElementById('val_hover_adr');
  const hudAdr = document.getElementById('hud_adr');
  if (!timeStr || !window._lastAdrData || !window._lastAdrData[timeStr]) {
    if (val) val.textContent = '—';
    if (hudAdr) hudAdr.textContent = '📊 ADR(14): —';
    return;
  }
  const adr = window._lastAdrData[timeStr];
  const text = `$${adr.pts.toFixed(2)} (${adr.pct.toFixed(1)}%)`;
  if (val) val.textContent = text;
  if (hudAdr) hudAdr.textContent = `📊 ADR(14): ${text}`;
}

function toggleShowExhaustion() {
  const chk = document.getElementById('chk_settings_show_exhaustion');
  const isChecked = chk ? chk.checked : true;
  const lbl = document.getElementById('lbl_hover_exhaustion');
  const hud = document.getElementById('chart_hover_hud');
  if (lbl) lbl.style.display = isChecked ? 'inline-flex' : 'none';
  if (hud && !isChecked) hud.style.display = 'none';
}

function toggleShowFilterReasons() {
  renderChartMarkersAndLines();
  if (window._lastHoverTime) {
    updateExhaustionHover(window._lastHoverTime);
  }
}

function updateExhaustionHover(timeStr) {
  const lbl = document.getElementById('lbl_hover_exhaustion');
  const val = document.getElementById('val_hover_exhaustion');
  const hud = document.getElementById('chart_hover_hud');
  const hudDate = document.getElementById('hud_date');
  const hudExh = document.getElementById('hud_exhaustion');
  const hudEp = document.getElementById('hud_ep_reason');
  const chk = document.getElementById('chk_settings_show_exhaustion');
  const isEnabled = chk ? chk.checked : true;

  const chkReasons = document.getElementById('chk_settings_show_reasons');
  const showReasons = chkReasons ? chkReasons.checked : false;

  if (!isEnabled && !showReasons) {
    if (lbl) lbl.style.display = 'none';
    if (hud) hud.style.display = 'none';
    return;
  }
  if (lbl) lbl.style.display = isEnabled ? 'inline-flex' : 'none';

  if (!timeStr) {
    if (val) { val.textContent = '—'; val.style.color = '#f43f5e'; }
    if (hud) hud.style.display = 'none';
    return;
  }

  // Exhaustion logic
  let exhText = '—';
  let exhColor = '#94a3b8';
  if (window._lastExhaustionData) {
    const exh = window._lastExhaustionData[timeStr];
    if (!exh) {
      exhText = 'N/A (Pre-EP)';
      exhColor = '#94a3b8';
    } else {
      const stopTag = exh.is_stopped ? ' [Stopped]' : '';
      if (exh.level === 'Stopped') {
        exhText = `Inactive (Stopped)`;
        exhColor = '#ef4444';
      } else {
        exhText = `${exh.pct.toFixed(1)}% (${exh.level})${stopTag}`;
        if (exh.prob >= 0.50) exhColor = '#ef4444'; // Red (Climax Trigger)
        else if (exh.prob >= 0.35) exhColor = '#f97316'; // Orange (High)
        else if (exh.prob >= 0.20) exhColor = '#f59e0b'; // Gold (Elevated)
        else exhColor = '#10b981'; // Green (Low)
      }
    }
  }

  if (val) {
    val.textContent = exhText;
    val.style.color = exhColor;
  }

  // EP Disqualification Reason logic on hover (only if toggled in settings)
  let hasEpInfo = false;
  if (hudEp) {
    if (showReasons && timeStr && window._allTickerEvents) {
      const epEv = window._allTickerEvents.find(e => e.date === timeStr);
      if (epEv) {
        hasEpInfo = true;
        if (epEv.is_qualified) {
          hudEp.innerHTML = `<span style="color:#10b981; font-weight:700;">⚡ Qualified EP</span> (+${epEv.gap_pct}%, RVOL ${epEv.rvol}x)`;
        } else {
          const reasonStr = epEv.disqualifications && epEv.disqualifications.length ? epEv.disqualifications.join(' · ') : 'Filtered';
          hudEp.innerHTML = `<span style="color:#f87171; font-weight:700;">🚫 Filtered:</span> <span style="color:#fca5a5; font-weight:600;">${reasonStr}</span> (+${epEv.gap_pct}%, ${epEv.rvol}x)`;
        }
        hudEp.style.display = 'inline-block';
      } else {
        hudEp.style.display = 'none';
      }
    } else {
      hudEp.style.display = 'none';
    }
  }

  if (hud && hudDate) {
    hudDate.textContent = timeStr;
    if (hudExh) {
      hudExh.textContent = `🔥 Exhaustion: ${exhText}`;
      hudExh.style.color = exhColor;
      hudExh.style.display = isEnabled ? 'inline' : 'none';
    }
    hud.style.display = (isEnabled || hasEpInfo) ? 'block' : 'none';
  }
}

function toggleChartSettings() {
  const p = document.getElementById('chart_settings_panel');
  if (!p) return;
  const isHidden = (p.style.display === 'none' || !p.style.display);
  p.style.display = isHidden ? 'flex' : 'none';
  const b = document.getElementById('btn_chart_settings');
  if (b) b.classList.toggle('active', isHidden);
  const bTool = document.getElementById('btn_tool_settings');
  if (bTool) bTool.classList.toggle('active', isHidden);
}

function syncSettingCheckbox(targetId, val) {
  const el = document.getElementById(targetId);
  if (el) el.checked = val;
}

function toggleLarsson() {
  const sEl = document.getElementById('chk_settings_larsson');
  const topEl = document.getElementById('chk_larsson');
  const isChecked = sEl ? sEl.checked : (topEl ? topEl.checked : true);
  if (topEl) topEl.checked = isChecked;
  if (sEl) sEl.checked = isChecked;
  updateNativeLarssonSeries(window._lastLarssonData);
  scheduleLarssonRender();
}

function toggleEma10() {
  if (!ema10Series) return;
  const sEl = document.getElementById('chk_settings_ema10');
  const topEl = document.getElementById('chk_ema10');
  const isChecked = sEl ? sEl.checked : (topEl ? topEl.checked : true);
  if (topEl) topEl.checked = isChecked;
  if (sEl) sEl.checked = isChecked;
  if (isChecked && window._lastEma10Data) {
    ema10Series.setData(window._lastEma10Data);
  } else {
    ema10Series.setData([]);
  }
}

function toggleEma20() {
  if (!ema20Series) return;
  const sEl = document.getElementById('chk_settings_ema20');
  const topEl = document.getElementById('chk_ema20');
  const isChecked = sEl ? sEl.checked : (topEl ? topEl.checked : true);
  if (topEl) topEl.checked = isChecked;
  if (sEl) sEl.checked = isChecked;
  if (isChecked && window._lastEma20Data) {
    ema20Series.setData(window._lastEma20Data);
  } else {
    ema20Series.setData([]);
  }
}

function toggleSma50() {
  if (!sma50Series) return;
  const sEl = document.getElementById('chk_settings_sma50');
  const topEl = document.getElementById('chk_sma50');
  const isChecked = sEl ? sEl.checked : (topEl ? topEl.checked : true);
  if (topEl) topEl.checked = isChecked;
  if (sEl) sEl.checked = isChecked;
  if (isChecked && window._lastSma50Data) {
    sma50Series.setData(window._lastSma50Data);
  } else {
    sma50Series.setData([]);
  }
}

function toggleVolMa20() {
  if (!volMa20Series) return;
  const sEl = document.getElementById('chk_settings_vol_ma20');
  const isChecked = sEl ? sEl.checked : true;
  if (isChecked && window._lastVolMa20Data) {
    volMa20Series.setData(window._lastVolMa20Data);
  } else {
    volMa20Series.setData([]);
  }
}

function onChartDisplaySettingChange() {
  renderChartMarkersAndLines();
}

function onToggleAllEpsChange() {
  const allEl = document.getElementById('chk_mark_all_eps');
  const filtEl = document.getElementById('chk_mark_filt_eps');
  if (allEl && allEl.checked && filtEl) {
    filtEl.checked = false;
  }
  const epsEl = document.getElementById('chk_mark_eps');
  if (epsEl) epsEl.checked = !!(allEl && allEl.checked);
  onChartDisplaySettingChange();
}

function onToggleFiltEpsChange() {
  const allEl = document.getElementById('chk_mark_all_eps');
  const filtEl = document.getElementById('chk_mark_filt_eps');
  if (filtEl && filtEl.checked && allEl) {
    allEl.checked = false;
  }
  const epsEl = document.getElementById('chk_mark_eps');
  if (epsEl) epsEl.checked = !!(filtEl && filtEl.checked);
  onChartDisplaySettingChange();
}

function onSettingsClimaxChange() {
  const pVal = document.getElementById('cfg_settings_climax_pct').value;
  const hVal = document.getElementById('cfg_settings_climax_hurdle').value;
  const topP = document.getElementById('cfg_climax_pct');
  const topH = document.getElementById('cfg_climax_hurdle');
  if (topP) topP.value = pVal;
  if (topH) topH.value = hVal;
  onStrategyConfigChange();
}

function onLarssonFastestChange() {
  const el = document.getElementById('cfg_larsson_fastest');
  let val = parseInt(el.value, 10);
  if (isNaN(val) || val < 2) val = 32;
  if (val > 100) val = 100;
  el.value = val;
  if (window._currentChartEvent) {
    loadChart(window._currentChartEvent);
  }
}

function loadFilters() {
  fetch('/api/filters')
    .then(r => r.json())
    .then(d => {
      const secSelect = document.getElementById('f_sector');
      (d.sectors || []).forEach(s => {
        const opt = document.createElement('option'); opt.value = s; opt.textContent = s;
        secSelect.appendChild(opt);
      });
      const thmSelect = document.getElementById('f_theme');
      (d.themes || []).forEach(t => {
        const opt = document.createElement('option'); opt.value = t; opt.textContent = t;
        thmSelect.appendChild(opt);
      });
      const yrSelect = document.getElementById('f_year');
      (d.years || []).forEach(y => {
        const opt = document.createElement('option'); opt.value = y; opt.textContent = y;
        yrSelect.appendChild(opt);
      });
    })
    .catch(err => console.error('Failed to load filters:', err));
}

function fetchEvents() {
  const p = new URLSearchParams({
    preset: currentPreset,
    outcome: document.getElementById('f_outcome').value,
    milestone: document.getElementById('f_milestone').value,
    sector: document.getElementById('f_sector').value,
    theme: document.getElementById('f_theme').value,
    retrace: document.getElementById('f_retrace').value,
    cpos: document.getElementById('f_cpos').value,
    subtype: document.getElementById('f_subtype').value,
    year: document.getElementById('f_year').value,
    recent_days: (() => {
      const el = document.getElementById('f_recent_days');
      if (!el) return '';
      if (el.value === 'custom') {
        const c = document.getElementById('f_recent_days_custom');
        return c ? c.value.trim() : '';
      }
      return el.value;
    })(),
    v2: document.getElementById('f_v2') ? document.getElementById('f_v2').value : '',
    prev_gap: document.getElementById('f_prev_gap') ? document.getElementById('f_prev_gap').value : '',
    calendar: document.getElementById('f_calendar') ? document.getElementById('f_calendar').value : '',
    rs: document.getElementById('f_rs') ? document.getElementById('f_rs').value : '',
    search: document.getElementById('f_search').value.trim().toUpperCase(),
    cond_veto_headwind: activeBoosters.veto_headwind ? '1' : '0',
    cond_win_sectors: activeBoosters.win_sectors ? '1' : '0',
    cond_tailwind: activeBoosters.tailwind ? '1' : '0',
    cond_48h: activeBoosters['48h'] ? '1' : '0',
    cond_elite_close: activeBoosters.elite_close ? '1' : '0',
    cond_held_5d: activeBoosters.held_5d ? '1' : '0',
    cond_no_prev_gap: activeBoosters.no_prev_gap ? '1' : '0',
    cond_rs90: activeBoosters.rs90 ? '1' : '0',
    t1_mode: stratConfig.t1_mode,
    use_trade1: stratConfig.use_trade1 ? '1' : '0',
    use_pyramid: stratConfig.use_pyramid ? '1' : '0',
    use_ml_climax: stratConfig.use_ml_climax ? '1' : '0',
    use_ml_stop: stratConfig.use_ml_stop ? '1' : '0',
    use_multileg: stratConfig.use_multileg ? '1' : '0',
    use_multileg_ml: stratConfig.use_multileg_ml ? '1' : '0',
    climax_partial_pct: stratConfig.climax_partial_pct,
    climax_r_hurdle: stratConfig.climax_r_hurdle,
  });

  fetch('/api/events?' + p.toString())
    .then(r => {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    })
    .then(d => {
      filteredEvents = d.events || [];
      updateKPIs(d.kpis);
      renderTable();
      const searchVal = document.getElementById('f_search').value.trim();
      const stillSelected = filteredEvents.some(e => e.symbol === selectedSym && e.date === selectedDate);
      if (filteredEvents.length > 0 && (!selectedSym || !stillSelected || searchVal)) {
        selectedSym = filteredEvents[0].symbol;
        selectedDate = filteredEvents[0].date;
        renderTable();
        loadChart(filteredEvents[0]);
      }
    })
    .catch(err => {
      console.error('Failed to load events:', err);
      document.getElementById('table-body').innerHTML = `<tr><td colspan="15" style="text-align:center; padding:30px; color:var(--red);">Error loading events: ${err.message}</td></tr>`;
    });
}

function updateKPIs(k) {
  if (!k) return;
  const countVal = (k.strat_count != null ? k.strat_count : k.count) || 0;
  document.getElementById('kpi_count').textContent = countVal.toLocaleString();
  const totalStudy = 6501;
  const pctOfStudy = ((countVal / totalStudy) * 100).toFixed(1);
  document.getElementById('kpi_pct').textContent = `${pctOfStudy}% of 10-Yr Study`;

  const evVal = k.strat_ev != null ? `${k.strat_ev >= 0 ? '+' : ''}${k.strat_ev.toFixed(2)} R` : '+0.00 R';
  const expEl = document.getElementById('kpi_expectancy');
  expEl.textContent = evVal;
  expEl.style.color = (k.strat_ev >= 0 ? 'var(--green)' : 'var(--red)');

  const evSub = stratConfig.use_ml_targets && stratConfig.use_ml_stop ? 'Per Trade · Full AI Exits' :
                (stratConfig.use_ml_targets ? 'Per Trade · ML Exhaustion Exits' :
                (stratConfig.use_ml_stop ? 'Per Trade · ML Trailing Stop' : 'Per Trade · Baseline 50MA Exit'));
  document.getElementById('kpi_ev_sub').textContent = evSub;

  const pnlVal = k.strat_pnl != null ? `${k.strat_pnl >= 0 ? '+' : ''}${k.strat_pnl.toLocaleString()} R` : '+0.0 R';
  const pnlEl = document.getElementById('kpi_pnl');
  pnlEl.textContent = pnlVal;
  pnlEl.style.color = (k.strat_pnl >= 0 ? 'var(--gold)' : 'var(--red)');

  const pnlSub = stratConfig.use_multileg ?
                 (stratConfig.use_multileg_ml ? 'Trade 1+2+3 (AI Filtered Multi-Leg)' : 'Trade 1+2+3 (Mechanical Multi-Leg)') :
                 'Trade 1 Only (Single Leg)';
  document.getElementById('kpi_pnl_sub').textContent = pnlSub;

  document.getElementById('kpi_winrate').textContent = (k.strat_winrate || 0).toFixed(1) + '%';
  document.getElementById('kpi_winrate_sub').textContent =
    `Avg Win: +${(k.strat_avg_win || 0).toFixed(1)}R · Avg Loss: ${(k.strat_avg_loss || 0).toFixed(1)}R`;

  const ddVal = k.strat_max_dd != null ? `${k.strat_max_dd.toFixed(2)} R` : '0.00 R';
  document.getElementById('kpi_dd_pf').textContent = ddVal;
  document.getElementById('kpi_dd_sub').textContent = `Profit Factor: ${(k.strat_pf || 0).toFixed(2)}`;

  // Keep right panel portfolio scorecard in sync
  const cardPnl = document.querySelector('#card_portfolio_stats .portfolio-grid .port-box:nth-child(1) .port-val');
  if (cardPnl) cardPnl.textContent = pnlVal;
  const cardEv = document.querySelector('#card_portfolio_stats .portfolio-grid .port-box:nth-child(2) .port-val');
  if (cardEv) cardEv.textContent = evVal;
  const cardWr = document.querySelector('#card_portfolio_stats .portfolio-grid .port-box:nth-child(3) .port-val');
  if (cardWr) cardWr.textContent = (k.strat_winrate || 0).toFixed(1) + '%';
  const cardDd = document.querySelector('#card_portfolio_stats .portfolio-grid .port-box:nth-child(4) .port-val');
  if (cardDd) cardDd.textContent = ddVal;
  const cardPf = document.querySelector('#card_portfolio_stats .portfolio-grid .port-box:nth-child(5) .port-val');
  if (cardPf) cardPf.textContent = (k.strat_pf || 0).toFixed(2);
  const cardAvg = document.querySelector('#card_portfolio_stats .portfolio-grid .port-box:nth-child(6) .port-val');
  if (cardAvg) cardAvg.textContent = `+${(k.strat_avg_win || 0).toFixed(1)}R / ${(k.strat_avg_loss || 0).toFixed(1)}R`;
}

function renderTable() {
  const tbody = document.getElementById('table-body');
  if (!filteredEvents.length) {
    tbody.innerHTML = '<tr><td colspan="15" style="text-align:center; padding:30px; color:var(--muted);">No matching EP events.</td></tr>';
    return;
  }

  filteredEvents.sort((a, b) => {
    let va = a[sortCol], vb = b[sortCol];
    if (va == null) return 1;
    if (vb == null) return -1;
    return ((va > vb) - (va < vb)) * (sortAsc ? 1 : -1);
  });

  const rows = filteredEvents.map(e => {
    const isSel = (e.symbol === selectedSym && e.date === selectedDate);
    const tagCls = e.outcome && e.outcome.includes('Runaway') ? 'tag-runaway' :
                   (e.outcome && e.outcome.includes('Digestion') ? 'tag-digestion' :
                   (e.outcome && e.outcome.includes('Trap') ? 'tag-trap' : 'tag-fade'));
    const retraceDisp = e.violated_48h ? '<span class="tag-violated">✗ Lost</span>' : '<span class="tag-held">✓ Held</span>';
    const c20 = (e.ret_20d != null && e.ret_20d >= 0 ? 'style="color:var(--green);"' : 'style="color:var(--red);"');
    const c60 = (e.ret_60d != null && e.ret_60d >= 0 ? 'style="color:var(--green);"' : 'style="color:var(--red);"');

    const stratColor = e.strat_r != null ? (e.strat_r > 0 ? 'var(--green)' : (e.strat_r < 0 ? 'var(--red)' : 'var(--muted)')) : 'var(--muted)';
    const stratDisp = e.strat_r != null
      ? `${e.strat_r >= 0 ? '+' : ''}${e.strat_r.toFixed(2)} R <span style="font-size:10px; opacity:0.8;">(${e.strat_ret != null && e.strat_ret >= 0 ? '+' : ''}${(e.strat_ret || 0).toFixed(1)}%)</span>`
      : '·';

    const prevGapBadge = e.prev_day_gap_up
      ? `<br><span style="color:#f59e0b; font-size:9.5px; font-weight:600;" title="Prior day (D-1) gapped up by ${e.prev_day_gap_pct}% (> 0.33×ADR)">⚠️ P-Gap +${Number(e.prev_day_gap_pct || 0).toFixed(0)}%</span>`
      : `<br><span style="color:#10b981; font-size:9.5px;" title="Clean pivot: no prior day gap-up > 0.33×ADR">✓ Clean</span>`;

    const calBadge = e.calendar_anomaly
      ? `<br><span style="color:#c084fc; font-size:9px; font-weight:600;" title="Special Volume Date: ${e.calendar_anomaly}">📅 ${e.calendar_anomaly}</span>`
      : '';

    const rsBadge = e.rs_score != null ? `<span style="font-size:9.5px; font-weight:700; padding:1px 4px; border-radius:3px; background:${e.rs_score >= 90 ? 'rgba(34,197,94,0.18); color:#4ade80; border:1px solid #16a34a;' : (e.rs_score >= 70 ? 'rgba(56,189,248,0.15); color:#38bdf8;' : 'rgba(148,163,184,0.15); color:#94a3b8;')}">RS ${Math.round(e.rs_score)}</span>` : '';
    const s2Badge = e.stage2 ? `<span style="font-size:9px; font-weight:700; color:#34d399;" title="Stage 2 Bullish Alignment">S2</span>` : '';
    const h15Badge = (e.dist_52w_high != null && e.dist_52w_high >= -15.0) ? `<span style="font-size:9px; font-weight:700; color:#38bdf8;" title="Within 15% 52W High">52W</span>` : '';
    const rsGroup = (rsBadge || s2Badge || h15Badge) ? `<br><div style="display:inline-flex; align-items:center; gap:3px; margin-top:2px;">${rsBadge}${s2Badge}${h15Badge}</div>` : '';

    return `<tr class="${isSel ? 'selected' : ''}" onclick="onRowClick('${e.symbol}','${e.date}')">
      <td class="tl">${e.date}${calBadge}</td>
      <td class="tl" style="font-weight:700; color:#fff;">${e.symbol}${rsGroup}</td>
      <td class="tl" style="max-width:130px; overflow:hidden; text-overflow:ellipsis;"><span style="color:#38bdf8; cursor:pointer; text-decoration:underline dotted;" title="Click to view ${e.sector} Stock Leaderboard" onclick="event.stopPropagation(); openGroupStocksModal('${e.sector}', 'sector')">${e.sector || '·'}</span></td>
      <td class="tl" style="max-width:130px; overflow:hidden; text-overflow:ellipsis;"><span style="color:#c084fc; cursor:pointer; text-decoration:underline dotted;" title="Click to view ${e.theme} Stock Leaderboard" onclick="event.stopPropagation(); openGroupStocksModal('${e.theme}', 'theme')">${e.theme || '·'}</span></td>
      <td>${e.gap_pct != null ? e.gap_pct.toFixed(1) + '%' + prevGapBadge : '·'}</td>
      <td>${e.rvol != null ? e.rvol.toFixed(1) + 'x' : '·'}</td>
      <td>${e.close_pos != null ? e.close_pos.toFixed(2) : '·'}</td>
      <td class="tl">${retraceDisp}</td>
      <td ${c20}>${e.ret_20d != null ? (e.ret_20d >= 0 ? '+' : '') + e.ret_20d.toFixed(1) + '%' : '·'}</td>
      <td ${c60}>${e.ret_60d != null ? (e.ret_60d >= 0 ? '+' : '') + e.ret_60d.toFixed(1) + '%' : '·'}</td>
      <td style="font-weight:700; color:var(--gold);">${e.max_gain != null ? e.max_gain.toFixed(1) + '%' : '·'}</td>
      <td style="font-weight:700; color:${stratColor};">${stratDisp}</td>
      <td class="tl"><span class="tag ${tagCls}">${e.outcome || '·'}</span></td>
      <td style="${e.ml_50 > 0.40 ? 'background-color:rgba(34, 197, 94, 0.2); font-weight:bold; color:#22c55e;' : ''}">${e.ml_50 != null ? (e.ml_50 * 100).toFixed(1) + '%' : '·'}</td>
      <td style="${e.ml_150 > 0.15 ? 'background-color:rgba(34, 197, 94, 0.2); font-weight:bold; color:#22c55e;' : ''}">${e.ml_150 != null ? (e.ml_150 * 100).toFixed(1) + '%' : '·'}</td>
    </tr>`;
  }).join('');

  tbody.innerHTML = rows;
  const elCount = document.getElementById('lbl_enlarged_stock_count');
  if (elCount) elCount.textContent = (filteredEvents ? filteredEvents.length : 0).toLocaleString();
}

function onRowClick(sym, dt) {
  selectedSym = sym; selectedDate = dt;
  renderTable();
  const ev = filteredEvents.find(e => e.symbol === sym && e.date === dt);
  if (ev) loadChart(ev);
}

function sortBy(col) {
  if (sortCol === col) sortAsc = !sortAsc;
  else { sortCol = col; sortAsc = false; }
  renderTable();
}

let eslFilterText = '';

function openEnlargedStockListModal() {
  const modal = document.getElementById('enlarged_stock_list_modal');
  if (!modal) return;
  modal.classList.add('active');
  const searchInput = document.getElementById('esl_search');
  if (searchInput) searchInput.value = '';
  eslFilterText = '';
  renderEnlargedStockList('');
  setTimeout(() => {
    if (searchInput) searchInput.focus();
    const selRow = document.querySelector('#esl_table_body tr.selected');
    if (selRow) selRow.scrollIntoView({ block: 'center', behavior: 'smooth' });
  }, 60);
}

function closeEnlargedStockListModal(e) {
  if (e && e.target && e.target.id !== 'enlarged_stock_list_modal' && !e.target.classList.contains('modal-close')) return;
  const modal = document.getElementById('enlarged_stock_list_modal');
  if (modal) modal.classList.remove('active');
}

function filterEnlargedStockList(val) {
  eslFilterText = (val || '').trim().toLowerCase();
  renderEnlargedStockList(eslFilterText);
}

function renderEnlargedStockList(query) {
  const tbody = document.getElementById('esl_table_body');
  if (!tbody) return;
  const countEl = document.getElementById('esl_count');
  const hdrCountEl = document.getElementById('lbl_enlarged_stock_count');
  const totalCount = filteredEvents ? filteredEvents.length : 0;
  if (hdrCountEl) hdrCountEl.textContent = totalCount.toLocaleString();

  const q = (query != null ? query : eslFilterText || '').toLowerCase();
  let list = filteredEvents || [];
  if (q) {
    list = list.filter(e => 
      (e.symbol && e.symbol.toLowerCase().includes(q)) ||
      (e.sector && e.sector.toLowerCase().includes(q)) ||
      (e.theme && e.theme.toLowerCase().includes(q)) ||
      (e.date && e.date.includes(q)) ||
      (e.outcome && e.outcome.toLowerCase().includes(q))
    );
  }

  if (countEl) {
    countEl.textContent = q ? `${list.length} / ${totalCount}` : totalCount.toLocaleString();
  }

  const sumEl = document.getElementById('esl_filter_summary');
  if (sumEl) {
    const activePreset = currentPreset || 'Custom';
    sumEl.textContent = `Preset: ${activePreset} · T1: ${(stratConfig.t1_mode||'delayed').toUpperCase()}`;
  }

  if (!list.length) {
    tbody.innerHTML = '<tr><td colspan="15" style="text-align:center; padding:30px; color:var(--muted);">No matching stocks found.</td></tr>';
    return;
  }

  const rows = list.map(e => {
    const isSel = (e.symbol === selectedSym && e.date === selectedDate);
    const tagCls = e.outcome && e.outcome.includes('Runaway') ? 'tag-runaway' :
                   (e.outcome && e.outcome.includes('Digestion') ? 'tag-digestion' :
                   (e.outcome && e.outcome.includes('Trap') ? 'tag-trap' : 'tag-fade'));
    const retraceDisp = e.violated_48h ? '<span class="tag-violated">✗ Lost</span>' : '<span class="tag-held">✓ Held</span>';
    const c20 = (e.ret_20d != null && e.ret_20d >= 0 ? 'style="color:var(--green);"' : 'style="color:var(--red);"');
    const c60 = (e.ret_60d != null && e.ret_60d >= 0 ? 'style="color:var(--green);"' : 'style="color:var(--red);"');

    const stratColor = e.strat_r != null ? (e.strat_r > 0 ? 'var(--green)' : (e.strat_r < 0 ? 'var(--red)' : 'var(--muted)')) : 'var(--muted)';
    const stratDisp = e.strat_r != null
      ? `${e.strat_r >= 0 ? '+' : ''}${e.strat_r.toFixed(2)} R <span style="font-size:10px; opacity:0.8;">(${e.strat_ret != null && e.strat_ret >= 0 ? '+' : ''}${(e.strat_ret || 0).toFixed(1)}%)</span>`
      : '·';

    const prevGapBadge = e.prev_day_gap_up
      ? `<br><span style="color:#f59e0b; font-size:9px; font-weight:600;" title="Prior day (D-1) gapped up by ${e.prev_day_gap_pct}% (> 0.33×ADR)">⚠️ P-Gap +${Number(e.prev_day_gap_pct || 0).toFixed(0)}%</span>`
      : `<br><span style="color:#10b981; font-size:9px;" title="Clean pivot: no prior day gap-up > 0.33×ADR">✓ Clean</span>`;

    const calBadge = e.calendar_anomaly
      ? `<br><span style="color:#c084fc; font-size:9px; font-weight:600;" title="Special Volume Date: ${e.calendar_anomaly}">📅 ${e.calendar_anomaly}</span>`
      : '';

    const rsBadge = e.rs_score != null ? `<span style="font-size:9px; font-weight:700; padding:1px 4px; border-radius:3px; background:${e.rs_score >= 90 ? 'rgba(34,197,94,0.18); color:#4ade80; border:1px solid #16a34a;' : (e.rs_score >= 70 ? 'rgba(56,189,248,0.15); color:#38bdf8;' : 'rgba(148,163,184,0.15); color:#94a3b8;')}">RS ${Math.round(e.rs_score)}</span>` : '';
    const s2Badge = e.stage2 ? `<span style="font-size:8.5px; font-weight:700; color:#34d399;" title="Stage 2 Bullish Alignment">S2</span>` : '';
    const h15Badge = (e.dist_52w_high != null && e.dist_52w_high >= -15.0) ? `<span style="font-size:8.5px; font-weight:700; color:#38bdf8;" title="Within 15% 52W High">52W</span>` : '';
    const rsGroup = (rsBadge || s2Badge || h15Badge) ? `<br><div style="display:inline-flex; align-items:center; gap:3px; margin-top:2px;">${rsBadge}${s2Badge}${h15Badge}</div>` : '';

    const subBadge = (e.subtype === 'dre')
      ? '<span style="background:rgba(244,63,94,0.2); color:#fb7185; padding:1px 4px; border-radius:3px; font-size:9px; font-weight:700;">DRE</span>'
      : '<span style="background:rgba(56,189,248,0.2); color:#38bdf8; padding:1px 4px; border-radius:3px; font-size:9px; font-weight:700;">EP</span>';

    return `<tr class="${isSel ? 'selected' : ''}" onclick="onEslRowClick('${e.symbol}','${e.date}')">
      <td class="tl">${e.date}${calBadge}</td>
      <td class="tl" style="font-weight:700; color:#fff; font-size:12px;">${e.symbol}${rsGroup}</td>
      <td class="tl">${subBadge}</td>
      <td class="tl" style="max-width:120px; overflow:hidden; text-overflow:ellipsis; color:#38bdf8;">${e.sector || '·'}</td>
      <td class="tl" style="max-width:120px; overflow:hidden; text-overflow:ellipsis; color:#c084fc;">${e.theme || '·'}</td>
      <td>${e.gap_pct != null ? e.gap_pct.toFixed(1) + '%' + prevGapBadge : '·'}</td>
      <td>${e.rvol != null ? e.rvol.toFixed(1) + 'x' : '·'}</td>
      <td>${e.close_pos != null ? e.close_pos.toFixed(2) : '·'}</td>
      <td class="tl">${retraceDisp}</td>
      <td ${c20}>${e.ret_20d != null ? (e.ret_20d >= 0 ? '+' : '') + e.ret_20d.toFixed(1) + '%' : '·'}</td>
      <td ${c60}>${e.ret_60d != null ? (e.ret_60d >= 0 ? '+' : '') + e.ret_60d.toFixed(1) + '%' : '·'}</td>
      <td style="font-weight:700; color:var(--gold);">${e.max_gain != null ? e.max_gain.toFixed(1) + '%' : '·'}</td>
      <td style="font-weight:700; color:${stratColor};">${stratDisp}</td>
      <td class="tl"><span class="tag ${tagCls}">${e.outcome || '·'}</span></td>
      <td style="${e.ml_50 > 0.40 ? 'background-color:rgba(34, 197, 94, 0.2); font-weight:bold; color:#22c55e;' : ''}">${e.ml_50 != null ? (e.ml_50 * 100).toFixed(1) + '%' : '·'}</td>
    </tr>`;
  }).join('');

  tbody.innerHTML = rows;
}

function onEslRowClick(sym, dt) {
  selectedSym = sym;
  selectedDate = dt;
  renderTable();
  const ev = filteredEvents.find(e => e.symbol === sym && e.date === dt);
  if (ev) loadChart(ev);
  closeEnlargedStockListModal();
}

function sortEslBy(col) {
  sortBy(col);
  renderEnlargedStockList();
}

function stepFilteredStock(delta) {
  if (!filteredEvents || !filteredEvents.length) return;
  let idx = filteredEvents.findIndex(e => e.symbol === selectedSym && e.date === selectedDate);
  if (idx === -1) idx = 0;
  else {
    idx = (idx + delta + filteredEvents.length) % filteredEvents.length;
  }
  const nextEv = filteredEvents[idx];
  if (nextEv) {
    selectedSym = nextEv.symbol;
    selectedDate = nextEv.date;
    renderTable();
    loadChart(nextEv);
    const modal = document.getElementById('enlarged_stock_list_modal');
    if (modal && modal.classList.contains('active')) {
      renderEnlargedStockList();
      setTimeout(() => {
        const selRow = document.querySelector('#esl_table_body tr.selected');
        if (selRow) selRow.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
      }, 50);
    }
  }
}


function loadChart(ev) {
  window._currentChartEvent = ev;
  loadDrawingsForSymbol(ev.symbol);
  document.getElementById('chart_sym').textContent = `${ev.symbol} — ${ev.date} (${(ev.subtype||'ep').toUpperCase()})`;
  const rsStr = (ev.rs_score != null) ? ` | RS: ${Math.round(ev.rs_score)}` : '';
  const s2Str = ev.stage2 ? ' (Stage 2)' : ((ev.dist_52w_high != null && ev.dist_52w_high >= -15.0) ? ' (≤15% 52W)' : '');
  document.getElementById('chart_sub').textContent =
    `Gap: +${(ev.gap_pct||0).toFixed(1)}% | RVOL: ${(ev.rvol||0).toFixed(1)}x${rsStr}${s2Str} | 20D: ${(ev.ret_20d||0).toFixed(1)}% | 60D: ${(ev.ret_60d||0).toFixed(1)}% | Peak: +${(ev.max_gain||0).toFixed(1)}%`;

  const lFastest = document.getElementById('cfg_larsson_fastest') ? document.getElementById('cfg_larsson_fastest').value : '32';
  const v2Val = document.getElementById('f_v2') ? document.getElementById('f_v2').value : '';
  const prevGapVal = document.getElementById('f_prev_gap') ? document.getElementById('f_prev_gap').value : '';
  const calendarVal = document.getElementById('f_calendar') ? document.getElementById('f_calendar').value : '';
  const rsVal = document.getElementById('f_rs') ? document.getElementById('f_rs').value : '';
  const recentDaysEl = document.getElementById('f_recent_days');
  const recentDaysVal = recentDaysEl ? recentDaysEl.value : '';
  const recentDaysParam = (recentDaysVal === 'custom' && document.getElementById('f_recent_days_custom')) ? document.getElementById('f_recent_days_custom').value : recentDaysVal;
  const subtypeVal = document.getElementById('f_subtype') ? document.getElementById('f_subtype').value : '';
  const chartUrl = `/api/chart?symbol=${ev.symbol}&date=${ev.date}&t1_mode=${stratConfig.t1_mode}&use_trade1=${stratConfig.use_trade1?1:0}&use_pyramid=${stratConfig.use_pyramid?1:0}&use_ml_climax=${stratConfig.use_ml_climax?1:0}&use_ml_stop=${stratConfig.use_ml_stop?1:0}&use_multileg=${stratConfig.use_multileg?1:0}&use_multileg_ml=${stratConfig.use_multileg_ml?1:0}&climax_partial_pct=${stratConfig.climax_partial_pct}&climax_r_hurdle=${stratConfig.climax_r_hurdle}&larsson_fastest=${lFastest}&v2=${v2Val}&prev_gap=${prevGapVal}&calendar=${encodeURIComponent(calendarVal)}&rs=${encodeURIComponent(rsVal)}&recent_days=${encodeURIComponent(recentDaysParam)}&subtype=${encodeURIComponent(subtypeVal)}`;

  fetch(chartUrl).then(r => r.json()).then(data => {
    if (!data || !data.bars || !data.bars.length) return;

    window._currentTickerHistory = data.ticker_history || [];
    window._allTickerEvents = data.all_ticker_events || [];
    window._lastEma10Data = data.ema10 || [];
    window._lastLarssonData = data.larsson || [];
    window._lastExhaustionData = data.exhaustion || {};
    window._lastAdrData = data.adr14 || {};
    updateExhaustionHover(null);
    updateAdnHover(null);
    if (data.larsson_spans) {
      const lbl = document.getElementById('lbl_larsson_spans');
      if (lbl) lbl.textContent = `(${data.larsson_spans.join(', ')})`;
    }

    // Definitive server metrics update for chart header (cures any 0.0% chip click issue)
    if (data.gap_pct != null || data.rvol != null) {
      const calPill = data.calendar_anomaly ? ` <span style="background:rgba(192,132,252,0.2); color:#c084fc; border:1px solid rgba(192,132,252,0.5); padding:1px 6px; border-radius:4px; font-size:10px; font-weight:700; margin-left:4px;" title="Special Calendar Volume Date: ${data.calendar_anomaly}">📅 ${data.calendar_anomaly}</span>` : '';
      document.getElementById('chart_sym').innerHTML = `${data.symbol} — ${data.date} (${(data.subtype || 'EP').toUpperCase()})${calPill}`;
      const mfeVal = data.forward_mfe_20d != null ? data.forward_mfe_20d : (data.dossier && data.dossier.ai_scores && data.dossier.ai_scores.forward_mfe_20d != null ? data.dossier.ai_scores.forward_mfe_20d : null);
      const mfeSub = mfeVal != null ? ` | 🎯 20D MFE: +${Number(mfeVal).toFixed(1)}%` : '';
      const rsStrSrv = (data.rs_score != null) ? ` | RS: ${Math.round(data.rs_score)}` : ((ev.rs_score != null) ? ` | RS: ${Math.round(ev.rs_score)}` : '');
      const s2StrSrv = (data.stage2 || ev.stage2) ? ' (Stage 2)' : (((data.dist_52w_high != null && data.dist_52w_high >= -15.0) || (ev.dist_52w_high != null && ev.dist_52w_high >= -15.0)) ? ' (≤15% 52W)' : '');
      document.getElementById('chart_sub').textContent =
        `Gap: +${(data.gap_pct || 0).toFixed(1)}% | RVOL: ${(data.rvol || 0).toFixed(1)}x${rsStrSrv}${s2StrSrv} | 20D: ${(data.ret_20d || 0).toFixed(1)}% | 60D: ${(data.ret_60d || 0).toFixed(1)}% | Peak: +${(data.max_gain != null ? data.max_gain : 0).toFixed(1)}%${mfeSub}`;
    }

    // 1. Sector / Theme Context (Right Pane)
    const d = data.dossier;
    
    // Day 5 V2 ML Intelligence Card
    if (d && d.ai_scores) {
      const v2Card = document.getElementById('card_v2_ml');
      const s = d.ai_scores;
      if (v2Card && (s.ml_50 != null || s.ml_100 != null)) {
        v2Card.style.display = 'flex';
        const p50 = s.ml_50 != null ? (s.ml_50 * 100).toFixed(1) : '·';
        const p100 = s.ml_100 != null ? (s.ml_100 * 100).toFixed(1) : '·';
        const p150 = s.ml_150 != null ? (s.ml_150 * 100).toFixed(1) : '·';
        const p200 = s.ml_200 != null ? (s.ml_200 * 100).toFixed(1) : '·';
        
        document.getElementById('v2_prob_50').textContent = p50 !== '·' ? `${p50}%` : '·';
        document.getElementById('v2_prob_100').textContent = p100 !== '·' ? `${p100}%` : '·';
        document.getElementById('v2_prob_150').textContent = p150 !== '·' ? `${p150}%` : '·';
        document.getElementById('v2_prob_200').textContent = p200 !== '·' ? `${p200}%` : '·';

        const p50Val = s.ml_50 || 0;
        const badge = document.getElementById('v2_status_badge');
        badge.textContent = `P(+50%): ${p50}%`;
        badge.className = 'pctile-badge ' + (p50Val >= 0.40 ? 'pctile-high' : (p50Val >= 0.20 ? 'pctile-mid' : 'pctile-low'));

        const verdictEl = document.getElementById('v2_pyramid_verdict');
        if (p50Val >= 0.20) {
          verdictEl.textContent = '✅ Qualified (+50% Add on Day 5)';
          verdictEl.style.color = 'var(--green)';
        } else {
          verdictEl.textContent = '❌ Unqualified (P < 20%)';
          verdictEl.style.color = 'var(--muted)';
        }

        const toxEl = document.getElementById('v2_toxicity_verdict');
        if (s.is_toxic) {
          toxEl.textContent = '⚠️ Toxic Footprint (High Fail Risk)';
          toxEl.style.color = 'var(--red)';
        } else {
          toxEl.textContent = '🛡️ Clean Institutional Absorption';
          toxEl.style.color = 'var(--green)';
        }

        const stopRow = document.getElementById('row_v2_dyn_stop');
        if (s.dynamic_stop_loss_pct != null) {
          stopRow.style.display = 'flex';
          document.getElementById('v2_dyn_stop_val').textContent = `${(Math.abs(s.dynamic_stop_loss_pct) * 100).toFixed(1)}% buffer`;
        } else {
          stopRow.style.display = 'none';
        }

        const mfeRow = document.getElementById('row_v2_mfe_20d');
        const curMfe = s.forward_mfe_20d != null ? s.forward_mfe_20d : data.forward_mfe_20d;
        if (curMfe != null) {
          if (mfeRow) mfeRow.style.display = 'flex';
          const mfeStr = `+${Number(curMfe).toFixed(1)}%`;
          if (document.getElementById('v2_mfe_20d_val')) document.getElementById('v2_mfe_20d_val').textContent = mfeStr;
          if (document.getElementById('ai_v2_mfe')) document.getElementById('ai_v2_mfe').textContent = mfeStr;
        } else if (mfeRow) {
          mfeRow.style.display = 'none';
        }

        const maeRow = document.getElementById('row_v2_mae_20d');
        const curMae = s.forward_mae_20d != null ? s.forward_mae_20d : data.forward_mae_20d;
        if (curMae != null) {
          if (maeRow) maeRow.style.display = 'flex';
          const maeStr = `-${Math.abs(Number(curMae)).toFixed(1)}%`;
          if (document.getElementById('v2_mae_20d_val')) document.getElementById('v2_mae_20d_val').textContent = maeStr;
          if (document.getElementById('ai_v2_mae')) document.getElementById('ai_v2_mae').textContent = maeStr;
        } else if (maeRow) {
          maeRow.style.display = 'none';
        }

        const seqRow = document.getElementById('row_v2_seq_20d');
        const curSeq = s.prob_mfe_first != null ? s.prob_mfe_first : data.prob_mfe_first;
        if (curSeq != null) {
          if (seqRow) seqRow.style.display = 'flex';
          const p = Number(curSeq);
          const isMfe = p >= 0.50;
          const winPct = isMfe ? (p * 100).toFixed(1) : ((1 - p) * 100).toFixed(1);
          const seqText = isMfe ? `MFE First (${winPct}%)` : `MAE First (${winPct}%)`;
          const seqColor = isMfe ? '#10b981' : '#f59e0b';
          const html = `<span style="color:${seqColor}; font-weight:700;">${seqText}</span>`;
          if (document.getElementById('v2_seq_20d_val')) document.getElementById('v2_seq_20d_val').innerHTML = html;
          if (document.getElementById('ai_v2_seq')) document.getElementById('ai_v2_seq').innerHTML = html;
        } else if (seqRow) {
          seqRow.style.display = 'none';
        }

        const barrierRow = document.getElementById('row_v2_barrier_20d');
        const curBarrier = s.prob_barrier_2r != null ? s.prob_barrier_2r : data.prob_barrier_2r;
        if (curBarrier != null) {
          if (barrierRow) barrierRow.style.display = 'flex';
          const pb = Number(curBarrier);
          const pbPct = (pb * 100).toFixed(1) + '%';
          const isHigh = pb >= 0.25;
          const color = isHigh ? '#34d399' : (pb >= 0.15 ? '#38bdf8' : '#94a3b8');
          const badge = isHigh ? ' <span style="font-size:9.5px; background:rgba(16,185,129,0.2); border:1px solid #10b981; border-radius:3px; padding:1px 4px; color:#34d399; font-weight:700;">HIGH EDGE</span>' : '';
          const html = `<span style="color:${color}; font-weight:700;">${pbPct}${badge}</span>`;
          if (document.getElementById('v2_barrier_20d_val')) document.getElementById('v2_barrier_20d_val').innerHTML = html;
          if (document.getElementById('ai_v2_barrier')) document.getElementById('ai_v2_barrier').innerHTML = html;
        } else if (barrierRow) {
          barrierRow.style.display = 'none';
        }
      } else if (v2Card) {
        v2Card.style.display = 'none';
      }

      if (s.dynamic_stop_loss_pct != null) {
        document.getElementById('ai_dynamic_stop').style.display = 'block';
        document.getElementById('ai_stop_val').textContent = (s.dynamic_stop_loss_pct * 100).toFixed(1) + '%';
        document.getElementById('ai_adv_warnings').style.display = 'block';
      } else {
        document.getElementById('ai_dynamic_stop').style.display = 'none';
      }
    }
    
    // Automatically trigger V2 load (defaults to institutional Day 5 conviction evaluation)
    const slider = document.getElementById('epSlider');
    if (slider) { 
        slider.value = 5; 
        onSliderMove(5);
    }

    try {
      if (d && d.sector_theme) {
      const st = d.sector_theme;
      document.getElementById('ctx_sec_name').textContent = st.sector || 'Unknown';
      const sec1El = document.getElementById('ctx_sec_m1');
      if (st.sec_m1_pctile != null) {
        sec1El.textContent = `1M: ${Math.round(st.sec_m1_pctile)}th`;
        sec1El.className = 'pctile-badge ' + (st.sec_m1_pctile >= 70 ? 'pctile-high' : (st.sec_m1_pctile >= 30 ? 'pctile-mid' : 'pctile-low'));
        sec1El.style.display = 'inline-block';
      } else { sec1El.style.display = 'none'; }

      const sec3El = document.getElementById('ctx_sec_m3');
      if (st.sec_m3_pctile != null) {
        sec3El.textContent = `3M: ${Math.round(st.sec_m3_pctile)}th`;
        sec3El.className = 'pctile-badge ' + (st.sec_m3_pctile >= 70 ? 'pctile-high' : (st.sec_m3_pctile >= 30 ? 'pctile-mid' : 'pctile-low'));
        sec3El.style.display = 'inline-block';
      } else { sec3El.style.display = 'none'; }

      document.getElementById('ctx_thm_name').textContent = st.theme || 'General';
      const thm1El = document.getElementById('ctx_thm_m1');
      if (st.thm_m1_pctile != null) {
        thm1El.textContent = `1M: ${Math.round(st.thm_m1_pctile)}th`;
        thm1El.className = 'pctile-badge ' + (st.thm_m1_pctile >= 70 ? 'pctile-high' : (st.thm_m1_pctile >= 30 ? 'pctile-mid' : 'pctile-low'));
        thm1El.style.display = 'inline-block';
      } else { thm1El.style.display = 'none'; }

      const badgeEl = document.getElementById('ctx_diag_badge');
      badgeEl.className = 'pctile-badge ' + (st.macro_status === 'tailwind' ? 'pctile-high' : (st.macro_status === 'drag' ? 'pctile-low' : 'pctile-mid'));
      badgeEl.textContent = (st.macro_status === 'tailwind' ? '🟢 ' : (st.macro_status === 'drag' ? '🔴 ' : '🟡 ')) + st.macro_diag;
      
      const descEl = document.getElementById('ctx_diag_desc');
      descEl.className = 'diag-pill ' + (st.macro_status === 'tailwind' ? 'diag-tailwind' : (st.macro_status === 'drag' ? 'diag-drag' : 'diag-neutral'));
      descEl.textContent = st.macro_desc;

      const rsScore = data.rs_score != null ? data.rs_score : (ev.rs_score != null ? ev.rs_score : null);
      const stage2 = data.stage2 != null ? data.stage2 : (ev.stage2 != null ? ev.stage2 : null);
      const dist52 = data.dist_52w_high != null ? data.dist_52w_high : (ev.dist_52w_high != null ? ev.dist_52w_high : null);

      const rsEl = document.getElementById('ctx_rs_badge');
      if (rsEl) {
        if (rsScore != null) {
          rsEl.textContent = `RS ${Math.round(rsScore)}`;
          rsEl.style.background = rsScore >= 90 ? 'rgba(34,197,94,0.2)' : (rsScore >= 70 ? 'rgba(56,189,248,0.2)' : 'rgba(239,68,68,0.2)');
          rsEl.style.color = rsScore >= 90 ? '#4ade80' : (rsScore >= 70 ? '#38bdf8' : '#f87171');
          rsEl.style.borderColor = rsScore >= 90 ? '#16a34a' : (rsScore >= 70 ? '#0284c7' : '#dc2626');
        } else {
          rsEl.textContent = 'RS --';
        }
      }
      const s2El = document.getElementById('ctx_stage2_badge');
      if (s2El) {
        if (stage2) {
          s2El.textContent = 'Stage 2 Bullish';
          s2El.style.background = '#064e3b';
          s2El.style.color = '#34d399';
          s2El.style.borderColor = '#059669';
        } else {
          s2El.textContent = 'Non-Stage 2';
          s2El.style.background = '#1e293b';
          s2El.style.color = '#94a3b8';
          s2El.style.borderColor = '#334155';
        }
      }
      const d52El = document.getElementById('ctx_dist52_badge');
      if (d52El) {
        if (dist52 != null) {
          d52El.textContent = `${dist52 >= 0 ? '+' : ''}${dist52.toFixed(1)}% 52W`;
          d52El.style.background = dist52 >= -15.0 ? '#0c2340' : '#1e293b';
          d52El.style.color = dist52 >= -15.0 ? '#38bdf8' : '#94a3b8';
          d52El.style.borderColor = dist52 >= -15.0 ? '#0284c7' : '#334155';
        } else {
          d52El.textContent = '--% 52W';
        }
      }
      document.getElementById('card_sec_thm').style.display = 'flex';
    }

    // Fundamental Catalyst & SEC EDGAR Filings Card
    if (d && d.catalyst) {
      const cat = d.catalyst;
      const catCard = document.getElementById('card_catalyst');
      if (catCard) catCard.style.display = 'block';
      const elCat = document.getElementById('cat_category');
      if (elCat) elCat.textContent = cat.category || 'Institutional Event';
      const elHead = document.getElementById('cat_headline');
      if (elHead) elHead.textContent = cat.headline || `${ev.symbol} Institutional Repricing`;
      const elAna = document.getElementById('cat_analysis');
      if (elAna) elAna.textContent = cat.analysis || `${ev.symbol} experienced an episodic volume surge.`;
      const elTier = document.getElementById('cat_tier_badge');
      if (elTier) elTier.textContent = cat.tier || 'Tier-1 Catalyst';

      const filingsList = document.getElementById('filings_list');
      const filingsCountBadge = document.getElementById('filing_count_badge');
      const filings = cat.sec_filings || [];
      if (filingsCountBadge) filingsCountBadge.textContent = `${filings.length} Filing${filings.length === 1 ? '' : 's'}`;

      if (filingsList) {
        if (!filings.length) {
          filingsList.innerHTML = '<div style="color:var(--muted); font-style:italic; padding:4px 0;">No official SEC filings within 3 days. Catalyst driven by press release, earnings release, or analyst upgrade.</div>';
        } else {
          filingsList.innerHTML = filings.map(f => {
            const is8K = f.form && (f.form.includes('8-K') || f.form.includes('6-K'));
            const badgeCol = is8K ? '#8b5cf6' : '#0284c7';
            const itemsText = f.items ? `· Items: <b>${f.items}</b>` : '';
            return `
              <div style="background:#131826; border:1px solid #202b3f; border-radius:4px; padding:5px 8px; display:flex; justify-content:space-between; align-items:center;">
                <div style="min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-right:8px;">
                  <span class="badge" style="background:${badgeCol}; color:#fff; font-size:9.5px; padding:1px 5px; border-radius:3px;">Form ${f.form}</span>
                  <span style="color:#cbd5e1; margin-left:6px; font-weight:600;">${f.date}</span>
                  <span style="color:#94a3b8; margin-left:4px; font-size:10px;">${itemsText}</span>
                </div>
                ${f.url ? `<a href="${f.url}" target="_blank" rel="noopener noreferrer" style="color:#38bdf8; text-decoration:none; font-weight:700; font-size:10.5px; flex-shrink:0;" title="View official SEC filing on EDGAR archive">View SEC EDGAR ↗</a>` : ''}
              </div>
            `;
          }).join('');
        }
      }

      const newsContainer = document.getElementById('sec_news_container');
      const newsList = document.getElementById('news_articles_list');
      const newsCountBadge = document.getElementById('news_count_badge');
      const rawArticles = cat.news_articles || [];
      const epDateObj = new Date(ev.date);
      // Strictly filter to contemporaneous articles (within 20 days of the episode)
      const newsArticles = rawArticles.filter(a => {
        if (!a || !a.date) return false;
        const artDate = new Date(a.date);
        const diffDays = Math.abs((artDate - epDateObj) / (1000 * 60 * 60 * 24));
        return !isNaN(diffDays) && diffDays <= 20;
      });
      if (newsCountBadge) newsCountBadge.textContent = `${newsArticles.length} Article${newsArticles.length === 1 ? '' : 's'}`;

      if (newsList) {
        if (!newsArticles.length) {
          if (newsContainer) newsContainer.style.display = filings.length ? 'none' : 'flex';
          newsList.innerHTML = '<div style="color:var(--muted); font-style:italic; padding:2px 0;">No external news headlines indexed in window.</div>';
        } else {
          if (newsContainer) newsContainer.style.display = 'flex';
          newsList.innerHTML = newsArticles.map(a => {
            return `
              <div style="background:#131826; border:1px solid #202b3f; border-radius:4px; padding:5px 8px; display:flex; justify-content:space-between; align-items:center;">
                <div style="min-width:0; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; margin-right:8px;">
                  <span class="badge" style="background:#4c1d95; color:#ddd6fe; font-size:9.5px; padding:1px 5px; border-radius:3px;">${a.source || 'Media'}</span>
                  <span style="color:#94a3b8; margin-left:6px; font-size:10px;">${a.date}</span>
                  <span style="color:#e2e8f0; margin-left:6px; font-weight:600;" title="${a.title}">${a.title}</span>
                </div>
                ${a.url ? `<a href="${a.url}" target="_blank" rel="noopener noreferrer" style="color:#c084fc; text-decoration:none; font-weight:700; font-size:10.5px; flex-shrink:0;" title="Read article">Read ↗</a>` : ''}
              </div>
            `;
          }).join('');
        }
      }
    } else {
      const catCard = document.getElementById('card_catalyst');
      if (catCard) catCard.style.display = 'none';
    }

    // 2. Stepper & Trade 1 Dossier
    if (d && d.windows && d.trade_1) {
      const w = d.windows;
      const tr1 = d.trade_1;

      const peadDrift = `${Math.round((ev.above_ema20_frac||0)*100)}% > 20 EMA · ${Math.round((ev.above_sma50_frac||0)*100)}% > 50 SMA`;
      document.getElementById('dossier_pead_badge').textContent = `PEAD: ${peadDrift}`;

      const w1Status = document.getElementById('w1_status');
      w1Status.textContent = w.w1.status;
      w1Status.style.color = (w.w1.close_pos >= 0.65 ? 'var(--green)' : 'var(--red)');
      document.getElementById('w1_detail').textContent = `Gap +${w.w1.gap_pct}% · RVOL ${w.w1.rvol}x · Pos ${w.w1.close_pos}`;

      const w2Status = document.getElementById('w2_status');
      w2Status.textContent = w.w2.status;
      w2Status.style.color = (w.w2.gap_and_go ? 'var(--accent)' : (w.w2.held_d1_low ? 'var(--gold)' : 'var(--red)'));
      document.getElementById('w2_detail').textContent = `Open ${w.w2.open_pct >= 0 ? '+' : ''}${w.w2.open_pct}% · Add: ${w.w2.add_triggered ? 'Triggered ✓' : 'Inside'}`;

      const w3Status = document.getElementById('w3_status');
      w3Status.textContent = w.w3.status;
      w3Status.style.color = (w.w3.held_absorption ? 'var(--green)' : 'var(--red)');
      document.getElementById('w3_detail').textContent = w.w3.held_absorption ? 'Upper 50% Body Held (Absorbed)' : '>50% Body Lost (Violated)';

      const w4Status = document.getElementById('w4_status');
      w4Status.textContent = w.w4.status;
      w4Status.style.color = (w.w4.close_5d_pct >= 0 ? 'var(--green)' : 'var(--red)');
      document.getElementById('w4_detail').textContent = `MFE +${w.w4.mfe_5d_pct}% · Low ${w.w4.held_low_5d ? 'Held ✓' : 'Breached ✗'}`;
      document.getElementById('card_stepper').style.display = 'flex';

      // Trade 1 Execution
      const lblTrEntry = document.getElementById('lbl_tr_entry');
      const lblTrAdd = document.getElementById('lbl_tr_add');
      const isDelayed = (tr1.entry_mode === 'delayed' || stratConfig.t1_mode === 'delayed');

      if (lblTrEntry) {
        lblTrEntry.textContent = isDelayed ? `Entry (Delayed Breakout on ${tr1.entry_date || 'Day 2-5'}):` : 'Entry (D1 Close):';
      }

      if (tr1.skipped) {
        if (isDelayed) {
          document.getElementById('tr_entry').textContent = 'Cancelled / $0 Capital Risked';
          document.getElementById('tr_stop').textContent = tr1.stop_price ? `$${tr1.stop_price.toFixed(2)}` : 'D1 Low';
          if (lblTrAdd) lblTrAdd.textContent = 'Day 5 Pyramid (+50%):';
          document.getElementById('tr_add').textContent = tr1.pyramid_added ? 'Active (+50% added on Day 5)' : 'Inactive (Day 5 Close < Entry)';
          document.getElementById('tr_exit_price').textContent = '$0.00 (No Position)';
          document.getElementById('tr_exit_reason').textContent = tr1.exit_reason || 'Cancelled / Defense Active';
          document.getElementById('tr_exit_reason').style.color = 'var(--muted)';
          document.getElementById('tr_hold').textContent = '0 sessions';
          document.getElementById('row_sma50_adh').style.display = 'none';
          if (document.getElementById('row_tr1_climax')) document.getElementById('row_tr1_climax').style.display = 'none';
          if (document.getElementById('row_tr1_trailer')) document.getElementById('row_tr1_trailer').style.display = 'none';
          document.getElementById('tr_result').textContent = '0.0% (+0.00 R)';
          document.getElementById('tr_result').style.color = 'var(--muted)';
          document.getElementById('tr_exec_status').textContent = 'CANCELLED / 0.00 R';
          document.getElementById('tr_exec_status').style.color = 'var(--muted)';
          document.getElementById('card_trade_exec').style.display = 'flex';
        } else {
          document.getElementById('tr_entry').textContent = 'Skipped';
          document.getElementById('tr_stop').textContent = 'Trade 1 Entry OFF';
          if (lblTrAdd) lblTrAdd.textContent = 'Secondary Add (D1 High):';
          document.getElementById('tr_add').textContent = '—';
          document.getElementById('tr_exit_price').textContent = 'No Position Taken';
          document.getElementById('tr_exit_reason').textContent = tr1.exit_reason || 'Skipped by User (Continuation Legs Only Mode)';
          document.getElementById('tr_exit_reason').style.color = 'var(--muted)';
          document.getElementById('tr_hold').textContent = '0 sessions';
          document.getElementById('row_sma50_adh').style.display = 'none';
          if (document.getElementById('row_tr1_climax')) document.getElementById('row_tr1_climax').style.display = 'none';
          if (document.getElementById('row_tr1_trailer')) document.getElementById('row_tr1_trailer').style.display = 'none';
          document.getElementById('tr_result').textContent = '0.0% (+0.00 R)';
          document.getElementById('tr_result').style.color = 'var(--muted)';
          document.getElementById('tr_exec_status').textContent = 'SKIPPED / 0.00 R';
          document.getElementById('tr_exec_status').style.color = 'var(--muted)';
          document.getElementById('card_trade_exec').style.display = 'flex';
        }
      } else {
        document.getElementById('tr_entry').textContent = `$${tr1.entry_price.toFixed(2)}`;
        document.getElementById('tr_stop').textContent = `$${tr1.stop_price.toFixed(2)} (-${tr1.risk_pct.toFixed(1)}% risk)`;
        if (isDelayed) {
          if (lblTrAdd) lblTrAdd.textContent = 'Day 5 Pyramid (+50%):';
          document.getElementById('tr_add').textContent = tr1.pyramid_added ? 'Active (+50% added on Day 5)' : 'Inactive (Day 5 Close < Entry)';
        } else {
          if (lblTrAdd) lblTrAdd.textContent = 'Secondary Add (D1 High):';
          document.getElementById('tr_add').textContent = `$${tr1.add_trigger_price.toFixed(2)}`;
        }

        document.getElementById('tr_exit_price').textContent = `$${tr1.exit_price.toFixed(2)} on ${tr1.exit_date}`;
        document.getElementById('tr_exit_reason').textContent = tr1.exit_reason;
        document.getElementById('tr_exit_reason').style.color = (tr1.stopped_out ? 'var(--red)' : '#38bdf8');
        document.getElementById('tr_hold').textContent = `${tr1.hold_days} sessions (~${Math.round(tr1.hold_days/21)} mos)`;

        const climaxRow = document.getElementById('row_tr1_climax');
        if (tr1.climax_exit_triggered && climaxRow) {
          climaxRow.style.display = 'flex';
          const cPct = tr1.climax_partial_pct != null ? `${Math.round(tr1.climax_partial_pct)}%` : '50%';
          document.getElementById('tr1_climax_val').textContent = `${cPct} sold at $${tr1.climax_exit_price.toFixed(2)} (+${tr1.climax_partial_r.toFixed(2)}R) on ${tr1.climax_exit_date}`;
        } else if (climaxRow) {
          climaxRow.style.display = 'none';
        }

        const trailerRow = document.getElementById('row_tr1_trailer');
        if (stratConfig.use_ml_stop && trailerRow) {
          const pctVal = tr1.dynamic_trailer_pct != null ? tr1.dynamic_trailer_pct : (d.ai_scores && d.ai_scores.dynamic_stop_loss_pct != null ? Math.abs(d.ai_scores.dynamic_stop_loss_pct * 100) : 16.8);
          const pctStr = pctVal.toFixed(1) + '%';
          trailerRow.style.display = 'flex';
          if (tr1.dynamic_trailer_active && tr1.dynamic_trailer_stop) {
            document.getElementById('tr1_trailer_val').textContent = `${pctStr} buffer ($${tr1.dynamic_trailer_stop.toFixed(2)})`;
          } else {
            const hVal = stratConfig.climax_r_hurdle ? stratConfig.climax_r_hurdle.toFixed(1) : '3.0';
            document.getElementById('tr1_trailer_val').textContent = `${pctStr} buffer (Inactive · < ${hVal}R hurdle)`;
          }
        } else if (trailerRow) {
          trailerRow.style.display = 'none';
        }

        const smaRow = document.getElementById('row_sma50_adh');
        if (tr1.sma50_adherence_pct != null) {
          smaRow.style.display = 'flex';
          const adhEl = document.getElementById('tr_sma50_adh');
          adhEl.textContent = `${tr1.sma50_adherence_pct}% of trend`;
          adhEl.style.color = (tr1.sma50_adherence_pct >= 70 ? 'var(--green)' : (tr1.sma50_adherence_pct >= 50 ? 'var(--gold)' : 'var(--red)'));
        } else {
          smaRow.style.display = 'none';
        }

        const resEl = document.getElementById('tr_result');
        const rSign1 = tr1.trade_r >= 0 ? '+' : '';
        resEl.textContent = `${tr1.trade_return_pct >= 0 ? '+' : ''}${tr1.trade_return_pct.toFixed(1)}% (${rSign1}${tr1.trade_r.toFixed(2)} R)`;
        resEl.style.color = (tr1.trade_r >= 0 ? 'var(--green)' : 'var(--red)');
        document.getElementById('tr_exec_status').textContent = `${rSign1}${tr1.trade_r.toFixed(2)} R`;
        document.getElementById('tr_exec_status').style.color = (tr1.trade_r >= 0 ? 'var(--green)' : 'var(--red)');
        document.getElementById('card_trade_exec').style.display = 'flex';
      }
    }

    // 2b. Ticker Historical EP genealogy bar (Both Center Pane & Dossier Card 0)
    const histBar = document.getElementById('ticker_history_bar');
    const histChips = document.getElementById('hist_chips');
    const histName = document.getElementById('hist_ticker_name');
    const histCount = document.getElementById('hist_count');

    const cardHist = document.getElementById('card_ticker_history');
    const dHistSym = document.getElementById('dossier_hist_sym');
    const dHistCount = document.getElementById('dossier_hist_count');
    const dHistChips = document.getElementById('dossier_hist_chips');

    // Historical genealogy chips for this ticker: show all historical setups across history
    let validHistory = (data.all_ticker_events && data.all_ticker_events.length > 0) ? data.all_ticker_events : (data.ticker_history || []);

    if (validHistory && validHistory.length > 0) {
      histName.textContent = data.symbol;
      histCount.textContent = validHistory.length;
      const chipsHtml = validHistory.map(h => {
        const isCurrent = (h.date === ev.date);
        const gainText = (h.max_gain != null && h.max_gain > 0) ? `+${h.max_gain.toFixed(0)}%` : `${h.gap_pct.toFixed(0)}%`;
        const disquals = (h.disqualifications && h.disqualifications.length > 0) ? `\\nDisqualifications: ${h.disqualifications.join(', ')}` : (h.is_qualified ? `\\nStatus: Qualified Institutional EP` : ``);
        const tooltip = `${h.date} (${(h.subtype||'ep').toUpperCase()})\\nGap: +${h.gap_pct}%, RVOL: ${h.rvol}x${disquals}`;
        return `<span class="hist-chip ${isCurrent ? 'active' : ''}" title="${tooltip}" onclick="onHistChipClick('${data.symbol}', '${h.date}', '${h.subtype}')">
          <span>${h.date}</span>
          <span class="hist-chip-gain">${gainText}</span>
        </span>`;
      }).join('');
      histChips.innerHTML = chipsHtml;
      histBar.style.display = 'flex';

      if (cardHist && dHistChips) {
        dHistSym.textContent = data.symbol;
        dHistCount.textContent = `${validHistory.length} Matching Setups (2016–2026)`;
        dHistChips.innerHTML = chipsHtml;
        cardHist.style.display = 'flex';
      }
    } else {
      histBar.style.display = 'none';
      if (cardHist) cardHist.style.display = 'none';
    }

    // 3. Trade 2 & 3 (Yellow Re-Entry Multi-Leg) Dossier
    const t2 = d ? d.trade_2 : null;
    const t3 = d ? d.trade_3 : null;
    const cardT2 = document.getElementById('card_trade2_exec');
    if (t2 && t2.has_reentry) {
      const netSeq = (t3 && t3.has_reentry) ? t3.combined_net_r : t2.combined_net_r;
      document.getElementById('t2_status_pill').textContent = `${t2.r_mult >= 0 ? '+' : ''}${t2.r_mult.toFixed(2)} R (Net: ${netSeq >= 0 ? '+' : ''}${netSeq.toFixed(2)} R)`;
      document.getElementById('t2_entry_val').textContent = `$${t2.entry_price.toFixed(2)} on ${t2.entry_date}`;
      document.getElementById('t2_stop_val').textContent = `$${t2.stop_price.toFixed(2)} (-${t2.risk_pct.toFixed(1)}% risk)`;
      document.getElementById('t2_blue_days').textContent = `${t2.cons_days} sessions (Pullback ${t2.drop_from_peak.toFixed(1)}% from peak)`;
      document.getElementById('t2_exit_val').textContent = `$${t2.exit_price.toFixed(2)} on ${t2.exit_date} (${t2.exit_reason})`;
      
      const rSign2 = t2.r_mult >= 0 ? '+' : '';
      document.getElementById('t2_return_val').textContent = `${t2.return_pct >= 0 ? '+' : ''}${t2.return_pct.toFixed(1)}% (${rSign2}${t2.r_mult.toFixed(2)} R)`;
      document.getElementById('t2_return_val').style.color = (t2.r_mult >= 0 ? 'var(--green)' : 'var(--red)');

      if (t2.prob_reentry != null) {
        document.getElementById('row_t2_ml_score').style.display = 'flex';
        document.getElementById('t2_ml_score_val').textContent = `${(t2.prob_reentry * 100).toFixed(1)}% (Institutional Gate Passed ≥40%)`;
      } else {
        document.getElementById('row_t2_ml_score').style.display = 'none';
      }

      const t3Section = document.getElementById('t3_section');
      if (t3 && t3.has_reentry) {
        document.getElementById('t3_entry_val').textContent = `$${t3.entry_price.toFixed(2)} on ${t3.entry_date}`;
        document.getElementById('t3_stop_val').textContent = `$${t3.stop_price.toFixed(2)} (-${t3.risk_pct.toFixed(1)}% risk)`;
        document.getElementById('t3_exit_val').textContent = `$${t3.exit_price.toFixed(2)} on ${t3.exit_date} (${t3.exit_reason})`;
        const rSign3 = t3.r_mult >= 0 ? '+' : '';
        document.getElementById('t3_return_val').textContent = `${t3.return_pct >= 0 ? '+' : ''}${t3.return_pct.toFixed(1)}% (${rSign3}${t3.r_mult.toFixed(2)} R)`;
        document.getElementById('t3_return_val').style.color = (t3.r_mult >= 0 ? 'var(--green)' : 'var(--red)');
        t3Section.style.display = 'flex';
      } else {
        t3Section.style.display = 'none';
      }

      const netSign = netSeq >= 0 ? '+' : '';
      document.getElementById('t2_combined_net_r').textContent = `${netSign}${netSeq.toFixed(2)} R (${netSeq >= 0 ? 'PROFIT' : 'LOSS'})`;
      document.getElementById('t2_combined_net_r').style.color = (netSeq >= 0 ? 'var(--green)' : 'var(--red)');

      document.getElementById('t2_details_box').style.display = 'flex';
      document.getElementById('t2_none_msg').style.display = 'none';
      cardT2.style.display = 'flex';
    } else {
      if (!stratConfig.use_multileg) {
        document.getElementById('t2_status_pill').textContent = 'Multi-Leg OFF';
        document.getElementById('t2_status_pill').style.color = '#94a3b8';
        document.getElementById('t2_none_msg').textContent = 'Multi-Leg (Trade 2 & 3) Re-entries are turned OFF in Strategy Configuration.';
      } else if (t2 && t2.ml_vetoed) {
        document.getElementById('t2_status_pill').textContent = 'ML Vetoed';
        document.getElementById('t2_status_pill').style.color = '#f59e0b';
        document.getElementById('t2_none_msg').textContent = t2.veto_reason || 'Re-Entry setup rejected by ML model (conviction < 40%).';
      } else {
        document.getElementById('t2_status_pill').textContent = 'No Re-Entry';
        document.getElementById('t2_status_pill').style.color = '#94a3b8';
        document.getElementById('t2_none_msg').textContent = 'No Second-Leg Re-Entry detected (did not re-flip Yellow within 45 sessions or retracement exceeded 55%).';
      }
      document.getElementById('t2_details_box').style.display = 'none';
      document.getElementById('t2_none_msg').style.display = 'block';
      cardT2.style.display = 'flex';
    }
  } catch (dossierErr) {
    console.error('Error populating dossier panels:', dossierErr);
  }

  // 4. Center Candlestick Chart
    candleSeries.setData(data.bars);
    volSeries.setData(data.volume);
    window._lastVolMa20Data = data.vol_ma20 || [];
    window._lastEma10Data = data.ema10 || [];
    window._lastEma20Data = data.ema20 || [];
    window._lastSma50Data = data.sma50 || [];
    window._lastLarssonData = data.larsson || [];
    window._lastChartData = data;

    if (data.larsson_spans && document.getElementById('lbl_larsson_spans')) {
      document.getElementById('lbl_larsson_spans').textContent = `(${data.larsson_spans.join(', ')})`;
    }

    toggleEma10();
    toggleEma20();
    toggleSma50();
    toggleVolMa20();
    toggleLarsson();
    updateLarssonLegendValues(null);

    renderChartMarkersAndLines(data);

    const container = document.getElementById('chart-container');
    chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
    chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.25 } });
    chart.priceScale('volume').applyOptions({ scaleMargins: { top: 0.82, bottom: 0.0 } });
    if (data.bars && data.bars.length > 0) {
      let evIdx = (data.event_index != null) ? data.event_index : data.bars.findIndex(b => b.time === ev.date);
      if (evIdx < 0) evIdx = data.bars.length - 1;
      const fromIdx = Math.max(0, evIdx - 35);
      const rawTo = Math.min(data.bars.length - 1, evIdx + 110);
      const toIdx = rawTo >= data.bars.length - 1 ? (data.bars.length - 1 + 14) : rawTo;
      chart.timeScale().applyOptions({ rightOffset: 14 });
      chart.timeScale().setVisibleLogicalRange({ from: fromIdx, to: toIdx });
    }
    requestAnimationFrame(() => {
      renderAllDrawings();
      renderLarssonRibbon();
    });
    setTimeout(() => {
      renderAllDrawings();
      renderLarssonRibbon();
    }, 60);
    setTimeout(() => {
      renderAllDrawings();
      renderLarssonRibbon();
    }, 180);
  });

}

function onHistChipClick(sym, dt, sub) {
  selectedSym = sym; selectedDate = dt;
  let ev = filteredEvents.find(e => e.symbol === sym && e.date === dt);
  if (!ev && window._currentTickerHistory) {
    const h = window._currentTickerHistory.find(x => x.date === dt);
    if (h) {
      ev = { symbol: sym, ...h };
    }
  }
  if (!ev) {
    ev = { symbol: sym, date: dt, subtype: sub || 'ep' };
  }
  loadChart(ev);
  renderTable();
}

function renderChartMarkersAndLines(data) {
  if (!data) data = window._lastChartData;
  if (!data || !candleSeries) return;

  const d = data.dossier;
  const ev = window._currentChartEvent || { date: data.date, symbol: data.symbol };

  // 1. Clear existing price lines
  activePriceLines.forEach(pl => {
    try { candleSeries.removePriceLine(pl); } catch (e) {}
  });
  activePriceLines = [];

  const markers = [];

  const showT1 = document.getElementById('chk_mark_t1') ? document.getElementById('chk_mark_t1').checked : false;
  const showT2 = document.getElementById('chk_mark_t2') ? document.getElementById('chk_mark_t2').checked : false;
  const showT3 = document.getElementById('chk_mark_t3') ? document.getElementById('chk_mark_t3').checked : false;
  const showAllEps = document.getElementById('chk_mark_all_eps') ? document.getElementById('chk_mark_all_eps').checked : (document.getElementById('chk_mark_eps') ? document.getElementById('chk_mark_eps').checked : true);
  const showFiltEps = document.getElementById('chk_mark_filt_eps') ? document.getElementById('chk_mark_filt_eps').checked : false;

  // 2. Trade 1 Markings & Price Lines
  const tr1 = d ? d.trade_1 : null;
  const isDelayed = (tr1 && (tr1.entry_mode === 'delayed' || stratConfig.t1_mode === 'delayed')) || (!tr1 && stratConfig.t1_mode === 'delayed');

  if (showT1) {
    if (tr1) {
      if (!tr1.skipped && tr1.entry_date) {
        markers.push({
          time: tr1.entry_date,
          position: 'belowBar',
          color: '#10b981',
          shape: 'arrowUp',
          text: `${isDelayed ? 'T1 Delayed Breakout' : 'T1 Close Entry'}: $${tr1.entry_price.toFixed(2)}`
        });
      } else if (tr1.skipped && isDelayed) {
        markers.push({
          time: ev.date,
          position: 'aboveBar',
          color: '#94a3b8',
          shape: 'circle',
          text: `T1 Cancelled (0 Risk): ${tr1.exit_reason}`
        });
      }
    } else if (!isDelayed && stratConfig.use_trade1) {
      markers.push({
        time: ev.date,
        position: 'belowBar',
        color: '#10b981',
        shape: 'arrowUp',
        text: `T1 EP Entry: $${data.bars && data.bars.find(b => b.time === ev.date)?.close || ''}`
      });
    }

    if (tr1 && !tr1.skipped && tr1.climax_exit_triggered && tr1.climax_exit_date) {
      const cPct = tr1.climax_partial_pct != null ? `${Math.round(tr1.climax_partial_pct)}%` : '50%';
      markers.push({
        time: tr1.climax_exit_date, position: 'aboveBar',
        color: '#eab308', shape: 'arrowDown',
        text: `🎯 ML Climax Exit (${cPct} at $${tr1.climax_exit_price}: +${tr1.climax_partial_r}R)`
      });
    }

    if (tr1 && !tr1.skipped && tr1.exit_date && tr1.exit_date !== '—') {
      markers.push({
        time: tr1.exit_date, position: 'aboveBar',
        color: tr1.stopped_out ? '#ef4444' : '#38bdf8', shape: 'arrowDown',
        text: `T1 Exit: ${tr1.trade_r >= 0 ? '+' : ''}${tr1.trade_r}R (${tr1.trade_return_pct}%)`
      });
    }

    if (data.level) {
      activePriceLines.push(candleSeries.createPriceLine({
        price: data.level, color: '#ef4444', lineWidth: 2, lineStyle: 2, axisLabelVisible: true, title: 'T1 Stop (D1 Low)'
      }));
    }
    if (data.trigger) {
      activePriceLines.push(candleSeries.createPriceLine({
        price: data.trigger, color: '#10b981', lineWidth: 1, lineStyle: 2, axisLabelVisible: true,
        title: isDelayed ? 'T1 Breakout Trigger (D1 High)' : 'T1 Add Trigger (D1 High)'
      }));
    }
    if (tr1 && tr1.dynamic_trailer_active && tr1.dynamic_trailer_stop) {
      const pctStr = (tr1.dynamic_trailer_pct != null) ? ` (${tr1.dynamic_trailer_pct.toFixed(1)}% buffer)` : '';
      activePriceLines.push(candleSeries.createPriceLine({
        price: tr1.dynamic_trailer_stop,
        color: '#f59e0b',
        lineWidth: 1,
        lineStyle: 2,
        axisLabelVisible: true,
        title: `🤖 ML Trailing Stop ($${tr1.dynamic_trailer_stop.toFixed(2)})${pctStr}`
      }));
    }
  }

  // 3. Trade 2 Markings & Price Lines
  const t2 = d ? d.trade_2 : null;
  if (showT2 && t2 && t2.has_reentry) {
    if (t2.entry_date) {
      markers.push({
        time: t2.entry_date, position: 'belowBar',
        color: '#fbbf24', shape: 'arrowUp',
        text: `T2 Yellow Re-Entry: $${t2.entry_price}`
      });
    }
    if (t2.exit_date) {
      markers.push({
        time: t2.exit_date, position: 'aboveBar',
        color: t2.stopped_out ? '#ef4444' : '#34d399', shape: 'arrowDown',
        text: `T2 Exit: ${t2.r_mult >= 0 ? '+' : ''}${t2.r_mult}R (${t2.return_pct}%)`
      });
    }
    if (t2.stop_price) {
      activePriceLines.push(candleSeries.createPriceLine({
        price: t2.stop_price, color: '#f59e0b', lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: `T2 Stop ($${t2.stop_price})`
      }));
    }
  }

  // 4. Trade 3 Markings & Price Lines
  const t3 = d ? d.trade_3 : null;
  if (showT3 && t3 && t3.has_reentry) {
    if (t3.entry_date) {
      markers.push({
        time: t3.entry_date, position: 'belowBar',
        color: '#a855f7', shape: 'arrowUp',
        text: `T3 3rd Yellow Flip: $${t3.entry_price}`
      });
    }
    if (t3.exit_date) {
      markers.push({
        time: t3.exit_date, position: 'aboveBar',
        color: t3.stopped_out ? '#ef4444' : '#c084fc', shape: 'arrowDown',
        text: `T3 Exit: ${t3.r_mult >= 0 ? '+' : ''}${t3.r_mult}R (${t3.return_pct}%)`
      });
    }
    if (t3.stop_price) {
      activePriceLines.push(candleSeries.createPriceLine({
        price: t3.stop_price, color: '#a855f7', lineWidth: 1, lineStyle: 3, axisLabelVisible: true, title: `T3 Stop ($${t3.stop_price})`
      }));
    }
  }

  // 5. EP Event Markers (all historical EPs for this symbol vs filtered)
  if (showAllEps || showFiltEps) {
    const chkReasons = document.getElementById('chk_settings_show_reasons');
    const showReasons = chkReasons ? chkReasons.checked : false;
    const history = showFiltEps ? (data.ticker_history || []) : (data.all_ticker_events || data.ticker_history || window._currentTickerHistory || []);
    history.forEach(h => {
      const isCur = (h.date === ev.date);
      const gapStr = h.gap_pct != null ? `+${h.gap_pct.toFixed(0)}%` : '';
      const rvolStr = h.rvol != null ? `${h.rvol.toFixed(1)}x` : '';
      const gainStr = (h.max_gain != null && h.max_gain > 0) ? `(+${h.max_gain.toFixed(0)}% run)` : '';
      const isQual = Boolean((h.is_qualified === true || h.is_qualified === 1) && (!h.disqualifications || h.disqualifications.length === 0) && (h.matches_filters !== false));
      const failReason = (h.disqualifications && h.disqualifications.length > 0) ? h.disqualifications[0] : (h.primary_reason || 'Filtered');

      let markerColor = '#06b6d4';
      let markerText = '';

      if (isCur) {
        markerColor = '#38bdf8';
        markerText = `⚡ SELECTED EP: ${gapStr} (RVOL ${rvolStr}) ${gainStr}`;
      } else if (showReasons) {
        if (isQual) {
          markerColor = '#10b981';
          markerText = `⚡ QUALIFIED EP: ${gapStr} (RVOL ${rvolStr}) ${gainStr}`;
        } else {
          markerColor = '#f87171';
          markerText = `🚫 FILTERED: ${failReason} (${gapStr} RVOL ${rvolStr})`;
        }
      } else {
        if (isQual) {
          markerColor = showFiltEps ? '#c084fc' : '#10b981';
          markerText = `⚡ QUALIFIED EP: ${gapStr} (RVOL ${rvolStr}) ${gainStr}`;
        } else {
          markerColor = '#64748b';
          markerText = `🚫 FILTERED EP: ${gapStr} (RVOL ${rvolStr})`;
        }
      }
      
      markers.push({
        time: h.date,
        position: 'belowBar',
        color: markerColor,
        shape: isCur ? 'circle' : (isQual ? 'circle' : 'square'),
        text: markerText
      });
    });
  }

  markers.sort((a, b) => (a.time < b.time ? -1 : (a.time > b.time ? 1 : 0)));
  candleSeries.setMarkers(markers);
}

// Attach filter listeners
['f_outcome', 'f_milestone', 'f_sector', 'f_theme', 'f_retrace', 'f_cpos', 'f_subtype', 'f_year', 'f_v2', 'f_prev_gap', 'f_calendar', 'f_recent_days', 'f_rs'].forEach(id => {
  const el = document.getElementById(id);
  if (el) el.addEventListener('change', (e) => {
    if (id === 'f_recent_days') {
      const customEl = document.getElementById('f_recent_days_custom');
      if (customEl) {
        if (e.target.value === 'custom') {
          customEl.style.display = 'inline-block';
          customEl.focus();
        } else {
          customEl.style.display = 'none';
          customEl.value = '';
        }
      }
    }
    if (id === 'f_rs') {
      activeBoosters.rs90 = (e.target.value === 'rs90_posture');
      const bEl = document.getElementById('b_rs90');
      if (bEl) bEl.classList.toggle('active', activeBoosters.rs90);
    }
    if (id === 'f_prev_gap') {
      activeBoosters.no_prev_gap = (e.target.value === 'no_gap');
      const bEl = document.getElementById('b_no_prev_gap');
      if (bEl) bEl.classList.toggle('active', activeBoosters.no_prev_gap);
    }
    fetchEvents();
  });
});
document.getElementById('f_search').addEventListener('input', fetchEvents);
const cRecentEl = document.getElementById('f_recent_days_custom');
if (cRecentEl) cRecentEl.addEventListener('input', fetchEvents);

let _appBooted = false;
function bootApp() {
  if (_appBooted) return;
  _appBooted = true;
  try { initChart(); } catch (e) { console.error('initChart error:', e); }
  try { loadFilters(); } catch (e) { console.error('loadFilters error:', e); }
  try { fetchEvents(); } catch (e) { console.error('fetchEvents error:', e); }
}

if (document.readyState === 'loading') {
  document.addEventListener('DOMContentLoaded', bootApp);
} else {
  bootApp();
}
window.addEventListener('load', () => {
  bootApp();
});
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return Response(HTML_TEMPLATE, mimetype="text/html")

@app.route("/api/download_handbook")
def api_download_handbook():
    pdf_path = Path("docs/EP_Pinnacle_Elite_Strategy_Handbook.pdf")
    if pdf_path.exists():
        return send_file(pdf_path, mimetype="application/pdf", as_attachment=False, download_name="EP_Pinnacle_Elite_Strategy_Handbook.pdf")
    return jsonify({"error": "Handbook PDF not found"}), 404

@app.route("/api/filters")
def api_filters():
    df = get_df()
    if df.empty:
        return jsonify({"sectors": [], "themes": [], "years": []})
    sectors = sorted([s for s in df["sector"].dropna().unique() if s])
    themes = sorted([t for t in df["theme"].dropna().unique() if t and t != "General"])
    years = sorted([int(y) for y in df["year"].dropna().unique()], reverse=True)
    return jsonify({"sectors": sectors, "themes": themes, "years": years})

@app.route("/api/group_stocks")
def api_group_stocks():
    group = request.args.get("group", "")
    kind = request.args.get("kind", "theme")
    if not group:
        return jsonify({"error": "Missing group"}), 400
    eng = thematic_engine.get_thematic_engine()
    return jsonify(eng.get_group_stocks(group, kind))

@app.route("/api/events")
def api_events():
    df = get_df()
    if df.empty:
        return jsonify({"events": [], "kpis": {}})

    q = df.copy()

    preset = request.args.get("preset", "all")
    if preset == "pinnacle":
        q = q[
            ((q["close_pos"] >= 0.65) | (q["subtype"] == "dre")) &
            (q["rvol"] >= 2.4) &
            ((q["gap_pct"] >= 5.0) | (q["subtype"].isin(["dre", "ep9m"]))) &
            (q["sector"].isin(TOP_SECTORS) | q["theme"].isin(TOP_THEMES)) &
            ((q["sec_m1_pctile"] >= 50) | (q["thm_m1_pctile"] >= 50))
        ]
    elif preset == "emerging":
        q = q[
            (q["close_pos"] >= 0.65) &
            (q["rvol"] >= 2.5) &
            ((q["sec_m1_pctile"] >= 65) | (q["thm_m1_pctile"] >= 65) | (q["sec_m3_pctile"] >= 65))
        ]
    elif preset == "sweet_spot":
        q = q[(q["close_pos"] >= 0.65) & (q["rvol"] >= 3.0) & (q["gap_pct"] >= 6.0)]
    elif preset == "sweet_spot_failures":
        q = q[(q["close_pos"] >= 0.65) & (q["rvol"] >= 3.0) & (q["gap_pct"] >= 6.0) & ((q["breached_d1_low_5d"]) | (q["outcome"] == "Gap & Crap Trap") | (q["ret_20d"] < 0))]
    elif preset == "compounders":
        top_clusters = [
            "Computer Hardware", "Semiconductors", "Biotechnology", "Semiconductor Equipment",
            "Bitcoin Miners", "Quantum Computing", "Uranium & Nuclear", "Clean Energy",
            "Software - Application", "Software - Infrastructure", "Aerospace & Defense"
        ]
        q = q[(q["sector"].isin(top_clusters) | q["theme"].isin(top_clusters))]
    elif preset == "traps":
        q = q[(q["violated_48h"]) | (q["close_pos"] < 0.50)]
    elif preset == "turnaround":
        q = q[(q["neglect_6m"] <= -15.0) & (q["rvol"] >= 4.0) & (q["close_pos"] >= 0.70)]
    elif preset == "high_beta":
        hb = ["Bitcoin Miners", "Quantum Computing", "Semiconductor Equipment", "Clean Energy", "Data Centers"]
        q = q[(q["theme"].isin(hb)) & (q["rvol"] >= 3.5)]
    elif preset == "idiosyncratic":
        is_headwind = (
            ((q["sec_m1_pctile"] < 35) & (q["sec_m3_pctile"] < 35)) |
            (q["thm_m1_pctile"] < 35)
        )
        q = q[
            is_headwind &
            (q["close_pos"] >= 0.80) &
            (q["rvol"] >= 6.0) &
            (q["dvol_m"] >= 75.0)
        ]
    elif preset == "conservative":
        q = q[
            (q["close_pos"] >= 0.65) &
            (q["rvol"] >= 2.5) &
            (~q["breached_d1_low_5d"])
        ]

    # Booster condition toggles
    if request.args.get("cond_veto_headwind") == "1":
        is_severe_headwind = (
            ((q["sec_m1_pctile"] < 35) & (q["sec_m3_pctile"] < 35)) |
            (q["thm_m1_pctile"] < 35)
        )
        q = q[~is_severe_headwind]
    if request.args.get("cond_win_sectors") == "1":
        q = q[q["sector"].isin(TOP_SECTORS) | q["theme"].isin(TOP_THEMES)]
    if request.args.get("cond_tailwind") == "1":
        q = q[(q["sec_m1_pctile"] >= 60) | (q["thm_m1_pctile"] >= 60)]
    if request.args.get("cond_48h") == "1":
        q = q[~q["violated_48h"]]
    if request.args.get("cond_elite_close") == "1":
        q = q[q["close_pos"] >= 0.80]
    if request.args.get("cond_held_5d") == "1":
        q = q[~q["breached_d1_low_5d"]]
    if request.args.get("cond_no_prev_gap") == "1":
        if "prev_day_gap_up" in q.columns:
            q = q[~q["prev_day_gap_up"]]
        elif "prev_day_gap_pct" in q.columns and "adr_pct" in q.columns:
            q = q[q["prev_day_gap_pct"] <= 0.33 * q["adr_pct"]]
        elif "prev_day_gap_pct" in q.columns:
            q = q[q["prev_day_gap_pct"] <= 1.5]
    if request.args.get("cond_rs90") == "1":
        if "rs_score" in q.columns and "stage2" in q.columns and "dist_52w_high" in q.columns:
            q = q[(q["rs_score"] >= 90) & ((q["stage2"] == True) | (q["dist_52w_high"] >= -15.0))]

    outcome = request.args.get("outcome")
    if outcome:
        q = q[q["outcome"] == outcome]

    milestone = request.args.get("milestone")
    if milestone == "tier_30_75":
        q = q[(q["max_gain"] >= 30.0) & (q["max_gain"] < 80.0)]
    elif milestone == "tier_80_150":
        q = q[(q["max_gain"] >= 80.0) & (q["max_gain"] < 200.0)]
    elif milestone == "tier_200_plus":
        q = q[q["max_gain"] >= 200.0]
    elif milestone == "30":
        q = q[q["max_gain"] >= 30.0]
    elif milestone == "50":
        q = q[q["hit_50pct"]]
    elif milestone == "100":
        q = q[q["hit_100pct"]]
    elif milestone == "200":
        q = q[q["hit_200pct"]]
    elif milestone == "300":
        q = q[q["hit_300pct"]]

    sector = request.args.get("sector")
    if sector:
        q = q[q["sector"] == sector]

    theme = request.args.get("theme")
    if theme:
        q = q[q["theme"] == theme]

    retrace = request.args.get("retrace")
    if retrace == "held":
        q = q[~q["violated_48h"]]
    elif retrace == "violated":
        q = q[q["violated_48h"]]

    cpos = request.args.get("cpos")
    if cpos == "elite":
        q = q[q["close_pos"] >= 0.85]
    elif cpos == "strong":
        q = q[(q["close_pos"] >= 0.65) & (q["close_pos"] < 0.85)]
    elif cpos == "weak":
        q = q[q["close_pos"] < 0.65]

    subtype = request.args.get("subtype")
    if subtype:
        q = q[q["subtype"] == subtype]

    year = request.args.get("year")
    if year:
        q = q[q["year"] == int(year)]

    search = request.args.get("search")
    if search:
        q = q[q["symbol"].str.contains(search, case=False, na=False)]

    v2_filter = request.args.get("v2")
    if v2_filter == "20":
        q = q[q["ml_50"] >= 0.20]
    elif v2_filter == "30":
        q = q[q["ml_50"] >= 0.30]
    elif v2_filter == "40":
        q = q[q["ml_50"] >= 0.40]
    elif v2_filter == "50":
        q = q[q["ml_50"] >= 0.50]
    elif v2_filter == "sub20":
        q = q[q["ml_50"] < 0.20]

    prev_gap = request.args.get("prev_gap")
    if prev_gap == "no_gap":
        if "prev_day_gap_up" in q.columns:
            q = q[~q["prev_day_gap_up"]]
        elif "prev_day_gap_pct" in q.columns and "adr_pct" in q.columns:
            q = q[q["prev_day_gap_pct"] <= 0.33 * q["adr_pct"]]
        elif "prev_day_gap_pct" in q.columns:
            q = q[q["prev_day_gap_pct"] <= 1.5]
    elif prev_gap == "gap_up":
        if "prev_day_gap_up" in q.columns:
            q = q[q["prev_day_gap_up"]]
        elif "prev_day_gap_pct" in q.columns and "adr_pct" in q.columns:
            q = q[q["prev_day_gap_pct"] > 0.33 * q["adr_pct"]]
        elif "prev_day_gap_pct" in q.columns:
            q = q[q["prev_day_gap_pct"] > 1.5]

    cal_filter = request.args.get("calendar", "")
    if cal_filter == "clean":
        if "is_mechanical_volume_date" in q.columns:
            q = q[(~q["is_mechanical_volume_date"]) | (q["gap_pct"] >= 8.0)]
    elif cal_filter == "opex":
        if "is_opex" in q.columns:
            q = q[q["is_opex"]]
    elif cal_filter == "quad":
        if "is_quad_witching" in q.columns:
            q = q[q["is_quad_witching"]]
    elif cal_filter == "russell":
        if "is_russell_recon" in q.columns:
            q = q[q["is_russell_recon"]]
    elif cal_filter == "month_end":
        if "is_month_end" in q.columns and "is_quarter_end" in q.columns:
            q = q[q["is_month_end"] | q["is_quarter_end"]]

    recent_days = request.args.get("recent_days")
    if recent_days:
        try:
            n_days = int(recent_days)
            if n_days > 0 and not df.empty:
                anchor_dt = pd.to_datetime(df["date"].max())
                cutoff_dt = (anchor_dt - pd.Timedelta(days=n_days)).strftime("%Y-%m-%d")
                q = q[q["date"] >= cutoff_dt]
        except (ValueError, TypeError):
            pass

    rs_filter = request.args.get("rs")
    if rs_filter and "rs_score" in q.columns:
        if rs_filter == "rs90_posture":
            q = q[(q["rs_score"] >= 90) & ((q["stage2"] == True) | (q["dist_52w_high"] >= -15.0))]
        elif rs_filter == "rs80_posture":
            q = q[(q["rs_score"] >= 80) & ((q["stage2"] == True) | (q["dist_52w_high"] >= -15.0))]
        elif rs_filter == "rs90":
            q = q[q["rs_score"] >= 90]
        elif rs_filter == "rs80":
            q = q[q["rs_score"] >= 80]
        elif rs_filter == "rs70":
            q = q[q["rs_score"] >= 70]
        elif rs_filter == "stage2":
            q = q[q["stage2"] == True]
        elif rs_filter == "hi15":
            q = q[q["dist_52w_high"] >= -15.0]
        elif rs_filter == "sub70":
            q = q[q["rs_score"] < 70]

    n = len(q)
    def _safe_float(val, default=0.0):
        if val is None or pd.isna(val):
            return default
        return float(val)
    t1_mode = request.args.get("t1_mode", "delayed")
    use_trade1 = request.args.get("use_trade1", "1") in ["1", "true", "True"]
    use_pyramid = request.args.get("use_pyramid", "1") in ["1", "true", "True"]
    use_ml_climax = request.args.get("use_ml_climax", "1") in ["1", "true", "True"]
    use_ml_stop = request.args.get("use_ml_stop", "1") in ["1", "true", "True"]
    use_multileg = request.args.get("use_multileg", "1") in ["1", "true", "True"]
    use_multileg_ml = request.args.get("use_multileg_ml", "1") in ["1", "true", "True"]
    try:
        climax_partial_pct = float(request.args.get("climax_partial_pct", "0.50"))
    except (ValueError, TypeError):
        climax_partial_pct = 0.50
    try:
        climax_r_hurdle = float(request.args.get("climax_r_hurdle", "3.0"))
    except (ValueError, TypeError):
        climax_r_hurdle = 3.0

    n = len(q)
    if n > 0:
        big_move_rate = _safe_float((q["max_gain"] >= 30.0).mean() * 100.0)
        tier_30_75 = _safe_float(((q["max_gain"] >= 30.0) & (q["max_gain"] < 80.0)).mean() * 100.0)
        tier_80_150 = _safe_float(((q["max_gain"] >= 80.0) & (q["max_gain"] < 200.0)).mean() * 100.0)
        win_5d = _safe_float((q["close_5d_pct"] > 0).mean() * 100.0) if "close_5d_pct" in q.columns else 0.0
        win_20d = _safe_float((q["ret_20d"] > 0).mean() * 100.0)
        win_60d = _safe_float((q["ret_60d"] > 0).mean() * 100.0) if "ret_60d" in q.columns else 0.0
        win_180d = _safe_float((q["ret_180d"] > 0).mean() * 100.0) if "ret_180d" in q.columns else 0.0

        trap_rate = _safe_float((q["outcome"] == "Gap & Crap Trap").mean() * 100.0)
        doubler_rate = _safe_float(q["hit_100pct"].mean() * 100.0)
        triple_rate = _safe_float(q["hit_200pct"].mean() * 100.0)
        mean_5d = _safe_float(q["close_5d_pct"].mean()) if "close_5d_pct" in q.columns else 0.0
        mean_20d = _safe_float(q["ret_20d"].mean()) if "ret_20d" in q.columns else 0.0
        mean_60d = _safe_float(q["ret_60d"].mean()) if "ret_60d" in q.columns else 0.0
        mean_180d = _safe_float(q["ret_180d"].dropna().mean()) if "ret_180d" in q.columns and len(q["ret_180d"].dropna()) > 0 else 0.0

        executed_trades = []
        strat_r_list = []
        strat_ret_list = []
        for _, r_ev in q.iterrows():
            ev_t1_r = 0.0
            ev_t1_ret = 0.0

            if use_trade1:
                if t1_mode == "delayed":
                    has_delayed = bool(r_ev.get("t1_delayed_has_entry", False))
                    p50 = float(r_ev.get("t1_delayed_prob_50", 0.0)) if pd.notna(r_ev.get("t1_delayed_prob_50")) else 0.0
                    if has_delayed:
                        if use_multileg_ml and p50 < 0.20:
                            pass # Vetoed by V2 Conviction Filter (< 0.20)
                        else:
                            if use_pyramid and use_ml_climax and use_ml_stop:
                                col = "t1_delayed_ai_opt_r"
                                base_col = "t1_delayed_dyn_pyramid_r"
                            elif use_pyramid and use_ml_climax:
                                col = "t1_delayed_climax_pyramid_r"
                                base_col = "t1_delayed_pyramid_r"
                            elif use_pyramid and use_ml_stop:
                                col = "t1_delayed_dyn_pyramid_r"
                                base_col = "t1_delayed_dyn_pyramid_r"
                            elif use_pyramid:
                                col = "t1_delayed_pyramid_r"
                                base_col = "t1_delayed_pyramid_r"
                            elif use_ml_climax and use_ml_stop:
                                col = "t1_delayed_climax_dyn_r"
                                base_col = "t1_delayed_dyn_r"
                            elif use_ml_climax:
                                col = "t1_delayed_climax_r"
                                base_col = "t1_delayed_r"
                            elif use_ml_stop:
                                col = "t1_delayed_dyn_r"
                                base_col = "t1_delayed_dyn_r"
                            else:
                                col = "t1_delayed_r"
                                base_col = "t1_delayed_r"

                            t1_r = float(r_ev.get(col, r_ev.get("t1_delayed_r", 0.0)))
                            if use_ml_climax and (climax_partial_pct != 0.50 or climax_r_hurdle != 3.0):
                                base_r = float(r_ev.get(base_col, r_ev.get("t1_delayed_r", 0.0)))
                                if bool(r_ev.get("t1_climax_triggered", False)):
                                    max_g = float(r_ev.get("max_gain", 0.0))
                                    risk_p = float(r_ev.get("risk_pct", 10.0))
                                    approx_max_r = max_g / risk_p if risk_p > 0 else 0.0
                                    if approx_max_r >= climax_r_hurdle:
                                        t1_r = base_r + 2.0 * climax_partial_pct * (t1_r - base_r)
                                    else:
                                        t1_r = base_r
                            ev_t1_r = t1_r
                            risk_p = float(r_ev.get("t1_delayed_risk_pct", 10.0)) if pd.notna(r_ev.get("t1_delayed_risk_pct")) else 10.0
                            if risk_p <= 0:
                                risk_p = 10.0
                            ev_t1_ret = round(t1_r * risk_p, 1)
                            executed_trades.append(t1_r)
                else:
                    # Day 1 Close Entry
                    if use_pyramid and use_ml_climax and use_ml_stop:
                        col = "t1_climax_dyn_pyramid_r"
                        base_col = "t1_dyn_pyramid_r"
                    elif use_pyramid and use_ml_climax:
                        col = "t1_climax_pyramid_r"
                        base_col = "t1_pyramid_r"
                    elif use_pyramid and use_ml_stop:
                        col = "t1_dyn_pyramid_r"
                        base_col = "t1_dyn_pyramid_r"
                    elif use_pyramid:
                        col = "t1_pyramid_r"
                        base_col = "t1_pyramid_r"
                    elif use_ml_climax and use_ml_stop:
                        col = "t1_climax_dyn_r"
                        base_col = "t1_dyn_r"
                    elif use_ml_climax:
                        col = "t1_climax_r"
                        base_col = "t1_real_r"
                    elif use_ml_stop:
                        col = "t1_dyn_r"
                        base_col = "t1_dyn_r"
                    else:
                        col = "t1_real_r"
                        base_col = "t1_real_r"

                    t1_r = float(r_ev.get(col, r_ev.get("t1_real_r", 0.0)))
                    if use_ml_climax and (climax_partial_pct != 0.50 or climax_r_hurdle != 3.0):
                        base_r = float(r_ev.get(base_col, r_ev.get("t1_real_r", 0.0)))
                        if bool(r_ev.get("t1_climax_triggered", False)):
                            max_g = float(r_ev.get("max_gain", 0.0))
                            risk_p = float(r_ev.get("risk_pct", 10.0))
                            approx_max_r = max_g / risk_p if risk_p > 0 else 0.0
                            if approx_max_r >= climax_r_hurdle:
                                t1_r = base_r + 2.0 * climax_partial_pct * (t1_r - base_r)
                            else:
                                t1_r = base_r
                    ev_t1_r = t1_r
                    risk_p = float(r_ev.get("risk_pct", 10.0)) if pd.notna(r_ev.get("risk_pct")) else 10.0
                    if risk_p <= 0:
                        risk_p = 10.0
                    if "t1_real_ret" in r_ev and pd.notna(r_ev.get("t1_real_ret")) and col == "t1_real_r":
                        ev_t1_ret = float(r_ev["t1_real_ret"])
                    else:
                        ev_t1_ret = round(t1_r * risk_p, 1)
                    executed_trades.append(t1_r)

            ev_extra_r = 0.0
            ev_extra_ret = 0.0
            if use_multileg and r_ev.get("t2_has_reentry", False):
                t2_val = float(r_ev.get("t2_real_r", 0.0))
                t2_track = str(r_ev.get("t2_track", ""))
                if use_multileg_ml:
                    t2_prob = r_ev.get("t2_prob_reentry", 0.5)
                    # HTF Continuation is high-conviction flag breakout; Base Ribbon requires >= 0.35 probability
                    if t2_track in ["htf_continuation", "track_a_htf"] or (pd.notna(t2_prob) and t2_prob >= 0.35):
                        executed_trades.append(t2_val)
                        ev_extra_r += t2_val
                        ev_extra_ret += round(t2_val * 10.0, 1)
                else:
                    executed_trades.append(t2_val)
                    ev_extra_r += t2_val
                    ev_extra_ret += round(t2_val * 10.0, 1)

            if use_multileg and r_ev.get("t3_has_reentry", False):
                t3_val = float(r_ev.get("t3_real_r", 0.0))
                if use_multileg_ml:
                    t3_prob = r_ev.get("t3_prob_reentry", 0.5)
                    if pd.notna(t3_prob) and t3_prob >= 0.35:
                        executed_trades.append(t3_val)
                        ev_extra_r += t3_val
                        ev_extra_ret += round(t3_val * 10.0, 1)
                else:
                    executed_trades.append(t3_val)
                    ev_extra_r += t3_val
                    ev_extra_ret += round(t3_val * 10.0, 1)

            strat_r_list.append(round(ev_t1_r + ev_extra_r, 2))
            strat_ret_list.append(round(ev_t1_ret + ev_extra_ret, 1))

        q = q.copy()
        q["strat_r"] = strat_r_list
        q["strat_ret"] = strat_ret_list

        trade_arr = np.array(executed_trades) if len(executed_trades) > 0 else np.array([0.0])
        wins = trade_arr[trade_arr > 0]
        losses = trade_arr[trade_arr <= 0]
        strat_count = len(executed_trades)
        strat_winrate = round(float(len(wins) / len(trade_arr) * 100.0), 1) if len(trade_arr) > 0 else 0.0
        strat_avg_win = round(float(wins.mean()), 1) if len(wins) > 0 else 0.0
        strat_avg_loss = round(float(losses.mean()), 1) if len(losses) > 0 else 0.0
        strat_ev = round(float(trade_arr.mean()), 2) if len(trade_arr) > 0 else 0.0
        strat_pnl = round(float(trade_arr.sum()), 1)
        strat_pnl_comp = round(strat_pnl * 0.70, 1)
        equity_curve = np.cumsum(trade_arr)
        peaks = np.maximum.accumulate(equity_curve)
        dd = equity_curve - peaks
        strat_max_dd = round(float(dd.min()), 2) if len(dd) > 0 else 0.0
        strat_pf = round(float(abs(wins.sum() / losses.sum())), 2) if len(losses) > 0 and losses.sum() != 0 else 0.0


        kpis = {
            "count": n,
            "strat_count": strat_count,
            "strat_ev": strat_ev,
            "strat_pnl": strat_pnl,
            "strat_pnl_comp": strat_pnl_comp,
            "strat_winrate": strat_winrate,
            "strat_avg_win": strat_avg_win,
            "strat_avg_loss": strat_avg_loss,
            "strat_max_dd": strat_max_dd,
            "strat_pf": strat_pf,
            "expectancy_r": strat_ev,
            "big_move_rate": round(big_move_rate, 1),
            "tier_30_75": round(tier_30_75, 1),
            "tier_80_150": round(tier_80_150, 1),
            "win_5d": round(win_5d, 1),
            "win_20d": round(win_20d, 1),
            "win_60d": round(win_60d, 1),
            "win_180d": round(win_180d, 1),
            "trap_rate": round(trap_rate, 1),
            "doubler_rate": round(doubler_rate, 1),
            "triple_rate": round(triple_rate, 1),
            "mean_5d": round(mean_5d, 1),
            "mean_20d": round(mean_20d, 1),
            "mean_60d": round(mean_60d, 1),
            "mean_180d": round(mean_180d, 1),
        }
    else:
        q = q.copy()
        q["strat_r"] = []
        q["strat_ret"] = []
        kpis = {
            "count": 0, "strat_count": 0, "strat_ev": 0.0, "strat_pnl": 0.0, "strat_pnl_comp": 0.0,
            "strat_winrate": 0.0, "strat_avg_win": 0.0, "strat_avg_loss": 0.0, "strat_max_dd": 0.0, "strat_pf": 0.0,
            "expectancy_r": 0.0, "big_move_rate": 0.0, "tier_30_75": 0.0, "tier_80_150": 0.0,
            "win_5d": 0.0, "win_20d": 0.0, "win_60d": 0.0, "win_180d": 0.0,
            "trap_rate": 0.0, "doubler_rate": 0.0, "triple_rate": 0.0,
            "mean_5d": 0.0, "mean_20d": 0.0, "mean_60d": 0.0, "mean_180d": 0.0
        }

    def _clean_val(v):
        if pd.isna(v) or v is None:
            return None
        if isinstance(v, (np.floating, float)):
            return round(float(v), 2)
        if isinstance(v, (np.integer, int)):
            return int(v)
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        return v

    q = q.sort_values("date", ascending=False)
    raw_records = q.to_dict(orient="records")
    records = [{k: _clean_val(v) for k, v in r.items()} for r in raw_records]
    try:
        hist_cats = ep_catalyst_enricher._load_json(ep_catalyst_enricher.HIST_CATALYSTS_PATH)
        cur_cats = ep_catalyst_enricher._load_json(ep_catalyst_enricher.CURATED_CATALYSTS_PATH)
        for r in records:
            s = r.get("symbol", "")
            d = r.get("date", "")
            c = hist_cats.get(f"{s}_{d}") or cur_cats.get(s)
            if c:
                r["catalyst_category"] = c.get("category")
                r["catalyst_headline"] = c.get("headline")
                r["has_sec_filings"] = len(c.get("sec_filings", [])) > 0
    except Exception:
        pass
    return jsonify({"events": records, "kpis": kpis})

def compute_dossier(sym: str, date_str: str, d: pd.DataFrame, pos: int, ev_row: dict | None,
                    t1_mode: str = "d1_close", use_pyramid: bool = True, use_ml_climax: bool = True,
                    use_ml_stop: bool = True, use_multileg: bool = True, use_multileg_ml: bool = True,
                    use_trade1: bool = True, ribbon_spans=(8, 12, 16, 21),
                    use_dynamic_trailer: bool | None = None, use_climax_exit: bool | None = None,
                    use_ml_targets: bool = True,
                    climax_partial_pct: float = 0.50,
                    climax_r_hurdle: float = 3.0):
    if use_dynamic_trailer is not None:
        use_ml_stop = bool(use_dynamic_trailer)
        use_dynamic_trailer = bool(use_dynamic_trailer)
    else:
        use_dynamic_trailer = False
    if use_climax_exit is not None:
        use_ml_climax = bool(use_climax_exit)
    d = d.copy()
    if "ema10" not in d.columns:
        d["ema10"] = d["close"].ewm(span=10, adjust=False).mean()
    if "ema20" not in d.columns:
        d["ema20"] = d["close"].ewm(span=20, adjust=False).mean()
    if "sma50" not in d.columns:
        d["sma50"] = d["close"].rolling(50, min_periods=1).mean()
    if "adr_pts" not in d.columns:
        d["adr_pts"] = (d["high"] - d["low"]).rolling(20, min_periods=1).mean()
    # Ensure intermediate ribbon is computed for requested spans
    s1, _, _, s4 = ribbon_spans
    if f'ribbon_ema{s1}' not in d.columns or f'ribbon_ema{s4}' not in d.columns or 'ribbon_state' not in d.columns:
        d = scanner_core.calc_intermediate_ribbon(d, spans=ribbon_spans)
    d1 = d.iloc[pos]
    d1_close = float(d1["close"])
    d1_open = float(d1["open"])
    d1_high = float(d1["high"])
    d1_low = float(d1["low"])
    risk1_pct = (d1_close - d1_low) / d1_close * 100.0 if d1_close > 0 else 11.1

    # Sector / Theme context
    sec = ev_row.get("sector", "Unknown") if ev_row else "Unknown"
    thm = ev_row.get("theme", "General") if ev_row else "General"
    sec_m1 = float(ev_row.get("sec_m1_pctile")) if ev_row and pd.notna(ev_row.get("sec_m1_pctile")) else None
    sec_m3 = float(ev_row.get("sec_m3_pctile")) if ev_row and pd.notna(ev_row.get("sec_m3_pctile")) else None
    thm_m1 = float(ev_row.get("thm_m1_pctile")) if ev_row and pd.notna(ev_row.get("thm_m1_pctile")) else None

    # Idiosyncratic Alpha check
    rvol_val = float(ev_row.get("rvol", 0.0)) if ev_row and pd.notna(ev_row.get("rvol")) else 0.0
    dvol_val = float(ev_row.get("dvol_m", 0.0)) if ev_row and pd.notna(ev_row.get("dvol_m")) else 0.0
    cpos_val = float(ev_row.get("close_pos", 0.0)) if ev_row and pd.notna(ev_row.get("close_pos")) else 0.0
    held_48h_val = not bool(ev_row.get("violated_48h", False)) if ev_row else True
    is_headwind = (thm_m1 is not None and thm_m1 <= 35) or (sec_m1 is not None and sec_m1 <= 35)
    is_idiosyncratic = is_headwind and (rvol_val >= 6.0 and dvol_val >= 75.0 and cpos_val >= 0.80 and held_48h_val)

    # Macro diagnosis
    if is_idiosyncratic:
        macro_diag = "🎯 Idiosyncratic Alpha Catalyst (0.50R Half-Heat)"
        macro_desc = f"Blowout catalyst volume (${dvol_val:.1f}M, RVOL {rvol_val:.1f}x) overrides {thm} sector lag. 10-Yr Study: 5.3% trap rate, +3.73 R EV. Strictly 0.50R risk, no Day 2 adds."
        macro_status = "tailwind"
    elif (thm_m1 is not None and thm_m1 >= 70) or (sec_m1 is not None and sec_m1 >= 75):
        macro_diag = "Strong Institutional Tailwind"
        macro_desc = "Top decile money flow sponsorship. High probability of multi-quarter PEAD continuation."
        macro_status = "tailwind"
    elif (thm_m1 is not None and thm_m1 <= 30) or (sec_m1 is not None and sec_m1 <= 25):
        macro_diag = "Institutional Drag / Headwind"
        macro_desc = "Lacking sector/theme momentum sponsorship. Prone to early churn or false breakout fader."
        macro_status = "drag"
    else:
        macro_diag = "Neutral / Market-In-Line Flow"
        macro_desc = "Sector and theme momentum aligned with broader market baseline."
        macro_status = "neutral"

    # Window 1: Day 1 Surge & Accumulation
    cpos = round(float(ev_row.get("close_pos", 0.5)), 2) if ev_row else 0.5
    w1 = {
        "gap_pct": round(float(ev_row.get("gap_pct", 0.0)), 1) if ev_row else 0.0,
        "rvol": round(float(ev_row.get("rvol", 0.0)), 1) if ev_row else 0.0,
        "dvol_m": round(float(ev_row.get("dvol_m", 0.0)), 1) if ev_row else 0.0,
        "close_pos": cpos,
        "status": "Elite Accumulation (Top 15%)" if cpos >= 0.85 else ("Strong Range (Top 35%)" if cpos >= 0.65 else "Weak Range (<0.65)")
    }

    # Window 2: Day 2 (18H Open & Breakout Add)
    w2 = {"status": "Pending / N/A"}
    if pos + 1 < len(d):
        d2 = d.iloc[pos + 1]
        d2_open = float(d2["open"])
        d2_high = float(d2["high"])
        d2_low = float(d2["low"])
        gap_go = d2_open >= d1_close
        add_trig = d2_high > d1_high
        held_d1_low = d2_low >= d1_low
        open_pct = (d2_open / d1_close - 1.0) * 100.0
        w2 = {
            "d2_open": round(d2_open, 2),
            "open_pct": round(open_pct, 1),
            "gap_and_go": bool(gap_go),
            "add_triggered": bool(add_trig),
            "held_d1_low": bool(held_d1_low),
            "status": "Gap & Go (+Add Triggered)" if (gap_go and add_trig) else ("Gap & Go" if gap_go else ("Inside Digestion" if held_d1_low else "Slid Below D1 Low"))
        }

    # Window 3: Day 3 (48H Absorption Gate)
    w3 = {"status": "Pending / N/A"}
    if ev_row:
        violated = bool(ev_row.get("violated_48h", False))
        d3_high = float(d.iloc[pos + 2]["high"]) if pos + 2 < len(d) else None
        broke_high_48h = bool(d3_high > d1_high) if d3_high is not None else False
        w3 = {
            "held_absorption": not violated,
            "broke_high_48h": broke_high_48h,
            "status": "✓ 48H Upper Body Absorbed" if not violated else "✗ 48H Violated (>50% body lost)"
        }

    # Window 4: Day 5 (Momentum Leg Resolution)
    w4 = {"status": "Pending / N/A"}
    if pos + 5 < len(d):
        sub5 = d.iloc[pos:pos+6]
        c5 = float(d.iloc[pos+5]["close"])
        c5_pct = (c5 / d1_close - 1.0) * 100.0
        mfe_5d = (sub5["high"].max() / d1_close - 1.0) * 100.0
        held_low_5d = bool(sub5["low"].min() >= d1_low)
        w4 = {
            "close_5d_pct": round(c5_pct, 1),
            "mfe_5d_pct": round(mfe_5d, 1),
            "held_low_5d": held_low_5d,
            "status": f"{c5_pct:+.1f}% Continuation" if held_low_5d and c5_pct > 0 else (f"{c5_pct:+.1f}% Consolidation" if held_low_5d else "Breached D1 Low (Stop Hit)")
        }

    # Trade 1: Base EP Simulation (Supports Day 1 Close and Delayed Breakout Modes)
    fwd = d.iloc[pos:min(len(d), pos + 250)].copy()
    t1_stopped = False
    t1_exit_bar = None
    t1_exit_price = None
    t1_peak = d1_close
    t1_entry_price = d1_close
    t1_stop_price = d1_low
    t1_risk_pct = risk1_pct
    t1_reason = ""
    seen_bull = False
    pyramid_added = False
    t1_skipped = False
    breakout_bar = None
    climax_triggered = False
    climax_exit_date = None
    climax_exit_price = None
    climax_r = 0.0
    trailer_active = False
    trailer_stop = d1_low
    trailer_buf_pct = 16.8
    final_trade_r = 0.0
    final_trade_ret = 0.0
    seen_above_sma50 = False
    from ep_ml_engine import engine

    if use_ml_stop:
        if ev_row and pd.notna(ev_row.get("dynamic_stop_loss_pct")):
            p_val = abs(float(ev_row["dynamic_stop_loss_pct"])) * 100.0
            if 2.0 <= p_val <= 40.0:
                trailer_buf_pct = p_val
        else:
            try:
                t_feat = engine.compute_rolling_features(sym, pos, min(len(d) - 1, pos + 5), df=d)
                if t_feat:
                    p_buf = float(engine.predict_dynamic_trailer(t_feat))
                    if p_buf < 0:
                        p_buf = abs(p_buf)
                    if 0 < p_buf <= 0.50:
                        p_buf = p_buf * 100.0
                    if 2.0 <= p_buf <= 40.0:
                        trailer_buf_pct = p_buf
            except Exception:
                pass

    if not use_trade1:
        t1_skipped = True
        t1_exit_reason = "Skipped by User (Trade 1 OFF)"
        t1_ret = 0.0
        t1_r = 0.0
        t1_exit_bar = 0
        t1_exit_price = 0.0
    elif t1_mode == "delayed":
        # Search Days 2 to 5 for breakout above Day 1 High
        fwd_window = fwd.iloc[1:min(len(fwd), 6)]
        breakout_bar = None
        shelf_low = d1_low
        cancelled = False

        for b_i in range(len(fwd_window)):
            b_low = float(fwd_window["low"].iloc[b_i])
            b_high = float(fwd_window["high"].iloc[b_i])
            b_open = float(fwd_window["open"].iloc[b_i])
            if b_low < d1_low:
                cancelled = True
                break
            if b_low < shelf_low:
                shelf_low = b_low
            if b_high > d1_high:
                breakout_bar = b_i + 1
                t1_entry_price = max(b_open, d1_high)
                break

        if cancelled:
            t1_skipped = True
            t1_exit_reason = "Cancelled / Defense Active (D1 Low Breached Before Trigger)"
            t1_ret = 0.0
            t1_r = 0.0
            t1_exit_bar = 0
            t1_exit_price = 0.0
            t1_stop_price = d1_low
        elif breakout_bar is None:
            t1_skipped = True
            t1_exit_reason = "Skipped (No Breakout Above D1 High within 5 Days)"
            t1_ret = 0.0
            t1_r = 0.0
            t1_exit_bar = 0
            t1_exit_price = 0.0
            t1_stop_price = d1_low
        else:
            # Triggered! Use ML dynamic stop or shelf low
            t1_stop_price = shelf_low
            try:
                feats = engine.compute_rolling_features(sym, pos, pos + breakout_bar)
                preds = engine.predict_rolling(feats) if feats else {}
                prob_50 = preds.get("prob_50", 0.0)
                if use_pyramid and prob_50 >= 0.20:
                    pyramid_added = True
                dyn_stop_pct = preds.get("dynamic_stop_loss_pct", None)
                if use_ml_stop and dyn_stop_pct is not None and not np.isnan(dyn_stop_pct):
                    buf = abs(float(dyn_stop_pct))
                    if buf > 1.0:
                        buf = buf / 100.0
                    cand_stop = t1_entry_price * (1.0 - buf)
                    t1_stop_price = max(shelf_low, min(cand_stop, t1_entry_price * 0.99))
            except Exception:
                pass

            t1_risk_pct = (t1_entry_price - t1_stop_price) / t1_entry_price * 100.0 if t1_entry_price > 0 else 10.0
            if t1_risk_pct <= 0.0:
                t1_risk_pct = 1.0
            t1_peak = t1_entry_price
            trailer_stop = t1_stop_price

            # Simulate forward from breakout bar
            d_entry_low = float(fwd["low"].iloc[breakout_bar])
            d_entry_open = float(fwd["open"].iloc[breakout_bar])
            if d_entry_low <= t1_stop_price:
                t1_stopped = True
                t1_exit_bar = breakout_bar
                t1_exit_price = d_entry_open if d_entry_open < t1_stop_price else t1_stop_price
                t1_reason = "Stop Hit (Entry Day)"
            else:
                for b in range(breakout_bar + 1, len(fwd)):
                    c = float(fwd["close"].iloc[b])
                    l = float(fwd["low"].iloc[b])
                    h = float(fwd["high"].iloc[b])
                    sma50 = fwd["sma50"].iloc[b] if "sma50" in fwd.columns else None
                    if h > t1_peak: t1_peak = h
                    if c > t1_entry_price: seen_bull = True

                    risk_pts = t1_entry_price - t1_stop_price
                    unrealized_r = (t1_peak - t1_entry_price) / risk_pts if risk_pts > 0 else 0.0

                    # Dynamic Trailer check (hurdle >= climax_r_hurdle)
                    if use_ml_stop and unrealized_r >= climax_r_hurdle and b >= breakout_bar + 2:
                        trailer_active = True
                        trail_from_peak = t1_peak * (1.0 - trailer_buf_pct / 100.0)
                        e20 = float(fwd["ema20"].iloc[b]) if "ema20" in fwd.columns else c
                        support_floor = e20 * 0.97
                        cand_stop = min(trail_from_peak, support_floor)
                        trailer_stop = max(trailer_stop, cand_stop)

                    # Dynamic Trailer exit check
                    if use_ml_stop and trailer_active and trailer_stop > t1_stop_price and l <= trailer_stop:
                        t1_exit_bar = b
                        o = float(fwd["open"].iloc[b])
                        t1_exit_price = o if o < trailer_stop else trailer_stop
                        t1_reason = "ML Trailing Stop Hit"
                        break

                    # Climax Partial Profit check
                    if use_ml_climax and not climax_triggered and unrealized_r >= climax_r_hurdle:
                        e20 = float(fwd["ema20"].iloc[b]) if "ema20" in fwd.columns else c
                        if (c - e20) / e20 >= 0.20 and (t1_peak - c) / t1_peak <= 0.035:
                            climax_triggered = True
                            climax_exit_price = c
                            climax_exit_date = fwd.index[b].strftime("%Y-%m-%d")
                            climax_r = ((climax_exit_price / t1_entry_price - 1.0) * 100.0) / t1_risk_pct if t1_risk_pct > 0 else 0.0

                    if l <= t1_stop_price:
                        t1_stopped = True
                        t1_exit_bar = b
                        o = float(fwd["open"].iloc[b])
                        t1_exit_price = o if o < t1_stop_price else t1_stop_price
                        t1_reason = "Stop Loss Hit"
                        break

                    if pd.notna(sma50) and c >= sma50:
                        seen_above_sma50 = True

                    if seen_above_sma50 and seen_bull and b >= breakout_bar + 4 and pd.notna(sma50) and c < sma50:
                        t1_exit_bar = b
                        t1_exit_price = c
                        t1_reason = "50 SMA Breakdown"
                        break

            if t1_exit_bar is None:
                t1_exit_bar = len(fwd) - 1
                t1_exit_price = float(fwd["close"].iloc[-1])
                t1_reason = "Active / Window End"

            t1_ret = (t1_exit_price / t1_entry_price - 1.0) * 100.0
            t1_r = t1_ret / t1_risk_pct if t1_risk_pct > 0 else 0.0

            if climax_triggered:
                climax_ret = (climax_exit_price / t1_entry_price - 1.0) * 100.0
                final_trade_r = climax_partial_pct * climax_r + (1.0 - climax_partial_pct) * t1_r
                final_trade_ret = climax_partial_pct * climax_ret + (1.0 - climax_partial_pct) * t1_ret
            else:
                final_trade_r = t1_r
                final_trade_ret = t1_ret

            if pyramid_added and t1_exit_bar > 4 and len(fwd) > 5:
                c5 = float(fwd["close"].iloc[4])
                risk_pts = t1_entry_price - t1_stop_price
                if risk_pts > 0 and c5 > t1_entry_price:
                    tranche2_r = 0.5 * (t1_exit_price - c5) / risk_pts
                    final_trade_r = round(final_trade_r + tranche2_r, 2)
    else:
        # Standard Day 1 Close Entry
        t1_entry_price = d1_close
        t1_stop_price = d1_low
        t1_risk_pct = risk1_pct
        current_stop = d1_low
        trailer_stop = d1_low

        for b in range(1, len(fwd)):
            c = float(fwd["close"].iloc[b])
            l = float(fwd["low"].iloc[b])
            h = float(fwd["high"].iloc[b])
            sma50 = fwd["sma50"].iloc[b] if "sma50" in fwd.columns else None
            if h > t1_peak: t1_peak = h
            if c > t1_entry_price: seen_bull = True

            risk_pts = d1_close - d1_low
            unrealized_r = (t1_peak - d1_close) / risk_pts if risk_pts > 0 else 0.0

            # Dynamic Trailer check (hurdle >= climax_r_hurdle)
            if use_ml_stop and unrealized_r >= climax_r_hurdle and b >= 3:
                trailer_active = True
                trail_from_peak = t1_peak * (1.0 - trailer_buf_pct / 100.0)
                e20 = float(fwd["ema20"].iloc[b]) if "ema20" in fwd.columns else c
                support_floor = e20 * 0.97
                cand_stop = min(trail_from_peak, support_floor)
                trailer_stop = max(trailer_stop, cand_stop)
                current_stop = max(current_stop, trailer_stop)

            # Dynamic Trailer exit check
            if use_ml_stop and trailer_active and trailer_stop > d1_low and l <= trailer_stop:
                t1_exit_bar = b
                o = float(fwd["open"].iloc[b])
                t1_exit_price = o if o < trailer_stop else trailer_stop
                t1_reason = "ML Trailing Stop Hit"
                break

            # Climax Partial Profit check
            if use_ml_climax and not climax_triggered and unrealized_r >= climax_r_hurdle:
                e20 = float(fwd["ema20"].iloc[b]) if "ema20" in fwd.columns else c
                if (c - e20) / e20 >= 0.20 and (t1_peak - c) / t1_peak <= 0.035:
                    climax_triggered = True
                    climax_exit_price = c
                    climax_exit_date = fwd.index[b].strftime("%Y-%m-%d")
                    climax_r = ((climax_exit_price / d1_close - 1.0) * 100.0) / risk1_pct

            if l <= current_stop:
                t1_stopped = True
                t1_exit_bar = b
                o = float(fwd["open"].iloc[b])
                t1_exit_price = o if o < current_stop else current_stop
                t1_reason = "Day 1 Low Stop Hit" if current_stop == d1_low else "ML Trailing Stop Hit"
                break

            if b == 4 and use_pyramid:
                try:
                    features = engine.compute_rolling_features(sym, pos, pos + 4)
                    if features is not None:
                        preds = engine.predict_rolling(features)
                        if preds.get("prob_50", 0.0) >= 0.20:
                            pyramid_added = True
                except Exception:
                    pass

            if pd.notna(sma50) and c >= sma50:
                seen_above_sma50 = True

            if seen_above_sma50 and seen_bull and pd.notna(sma50) and c < sma50 and b >= 10:
                t1_exit_bar = b
                t1_exit_price = c
                t1_reason = "50 SMA Breakdown"
                break

        if t1_exit_bar is None:
            t1_exit_bar = len(fwd) - 1
            t1_exit_price = float(fwd["close"].iloc[-1])
            t1_reason = "Active / Window End"

        t1_ret = (t1_exit_price / d1_close - 1.0) * 100.0
        t1_r = t1_ret / risk1_pct if risk1_pct > 0 else 0.0

        if climax_triggered:
            climax_ret = (climax_exit_price / d1_close - 1.0) * 100.0
            final_trade_r = climax_partial_pct * climax_r + (1.0 - climax_partial_pct) * t1_r
            final_trade_ret = climax_partial_pct * climax_ret + (1.0 - climax_partial_pct) * t1_ret
        else:
            final_trade_r = t1_r
            final_trade_ret = t1_ret

        if pyramid_added and t1_exit_bar > 4 and len(fwd) > 5:
            c5 = float(fwd["close"].iloc[4])
            risk1_dollars = d1_close - d1_low
            if risk1_dollars > 0 and c5 > d1_close:
                tranche2_r = 0.5 * (t1_exit_price - c5) / risk1_dollars
                final_trade_r = round(final_trade_r + tranche2_r, 2)

    # 50-Day SMA Institutional Baseline adherence
    sma50_adh = None
    if "sma50" in fwd.columns and t1_exit_bar and t1_exit_bar > 0:
        fwd_hold = fwd.iloc[1:t1_exit_bar + 1]
        valid_sma = fwd_hold.dropna(subset=["sma50"])
        if len(valid_sma) > 0:
            held_cnt = (valid_sma["close"] >= valid_sma["sma50"]).sum()
            sma50_adh = round(float(held_cnt) / len(valid_sma) * 100.0, 1)

    t1_entry_date = None
    if t1_mode == "delayed":
        if breakout_bar is not None and breakout_bar < len(fwd):
            t1_entry_date = fwd.index[breakout_bar].strftime("%Y-%m-%d")
    else:
        if len(fwd) > 0:
            t1_entry_date = fwd.index[0].strftime("%Y-%m-%d")

    trade_1 = {
        "skipped": bool(t1_skipped),
        "entry_mode": str(t1_mode),
        "entry_date": t1_entry_date,
        "entry_price": round(t1_entry_price, 2),
        "stop_price": round(t1_stop_price, 2),
        "risk_pct": round(t1_risk_pct, 1),
        "add_trigger_price": round(d1_high, 2),
        "exit_date": fwd.index[t1_exit_bar].strftime("%Y-%m-%d") if t1_exit_bar and t1_exit_bar < len(fwd) else "—",
        "exit_price": round(t1_exit_price, 2) if t1_exit_price else 0.0,
        "exit_reason": t1_reason if not t1_skipped else t1_exit_reason,
        "stopped_out": bool(t1_stopped),
        "hold_days": int(t1_exit_bar) if t1_exit_bar else 0,
        "return_pct": round(final_trade_ret, 1),
        "r_mult": round(final_trade_r, 2),
        "trade_return_pct": round(final_trade_ret, 1),
        "trade_r": round(final_trade_r, 2),
        "climax_exit_triggered": bool(climax_triggered),
        "climax_exit_date": climax_exit_date,
        "climax_exit_price": round(climax_exit_price, 2) if climax_exit_price else None,
        "climax_partial_r": round(climax_r, 2) if climax_triggered else None,
        "climax_partial_pct": round(climax_partial_pct * 100.0, 1),
        "climax_r_hurdle": round(climax_r_hurdle, 1),
        "dynamic_trailer_active": bool(trailer_active),
        "dynamic_trailer_stop": round(trailer_stop, 2) if trailer_active else None,
        "dynamic_trailer_pct": round(trailer_buf_pct, 1),
        "sma50_adherence_pct": sma50_adh,
        "pyramid_added": bool(pyramid_added),
        "pyramid_note": "AI Pyramid (+50% size on Day 5 V2 Conviction)" if pyramid_added else None
    }

    t1_r = final_trade_r

    trade_2 = {"has_reentry": False}
    trade_3 = {"has_reentry": False}
    t2_exit_bar = None
    t2_r = 0.0
    t2_track = None

    if not use_multileg:
        trade_2["skipped"] = True
        trade_3["skipped"] = True
    else:
        # Track 1 Evaluation: Institutional Undercut & Reclaim (U&R)
        # Triggered when Trade 1 stopped out at Day 1 Low within the first 10 trading sessions
        ur_signal_bar = None
        ur_stop = None
    
        if t1_stopped and 1 <= t1_exit_bar <= 10:
            shakeout_low = float(fwd["low"].iloc[t1_exit_bar])
            controlled_ur = (shakeout_low >= d1_low * 0.85)
    
            # Scan subsequent sessions up to 15 sessions post stop-out
            if controlled_ur:
                ur_end_search = min(len(fwd), t1_exit_bar + 16)
                for b in range(t1_exit_bar + 1, ur_end_search):
                    l_b = float(fwd["low"].iloc[b])
                    c_b = float(fwd["close"].iloc[b])
                    if l_b < shakeout_low:
                        shakeout_low = l_b
    
                    # Controlled check: undercut low must stay within 15% of Day 1 Low
                    if shakeout_low < d1_low * 0.85:
                        controlled_ur = False
                        break
    
                    # Entry trigger: close back ABOVE Day 1 Low
                    if c_b >= d1_low:
                        ur_signal_bar = b
                        ur_stop = round(shakeout_low, 2)
                        break
    
            if controlled_ur and ur_signal_bar is not None:
                entry_bar = ur_signal_bar + 1
                if entry_bar < len(fwd):
                    t2_entry = float(fwd["open"].iloc[entry_bar])
                    t2_risk_pct = (t2_entry - ur_stop) / t2_entry * 100.0
    
                    if 1.0 <= t2_risk_pct <= 35.0:
                        t2_stopped = False
                        t2_exit_price = None
                        dyn_active = False
                        dyn_trail = ur_stop

                        ur_feats = engine.compute_ur_reentry_features(sym, pos, pos + t1_exit_bar, pos + ur_signal_bar, ur_stop, ribbon_spans=ribbon_spans, df=d)
                        ur_pred = engine.predict_ur_reentry(ur_feats) if ur_feats else {"prob_win": 0.5, "is_qualified": True}

                        # Zero-lookahead Day 1 check on entry bar
                        day1_low = float(fwd["low"].iloc[entry_bar])
                        day1_open = float(fwd["open"].iloc[entry_bar])
                        if day1_low <= ur_stop:
                            t2_stopped = True
                            t2_exit_bar = entry_bar
                            t2_exit_price = day1_open if day1_open < ur_stop else ur_stop
                            t2_reason = "Undercut Low Stop Hit (Day 1)"
                        else:
                            t2_peak_hold = t2_entry
                            risk_pts = t2_entry - ur_stop
    
                            for b in range(entry_bar + 1, len(fwd)):
                                c = float(fwd["close"].iloc[b])
                                l = float(fwd["low"].iloc[b])
                                h = float(fwd["high"].iloc[b])
                                b_open = float(fwd["open"].iloc[b])
                                s = fwd["ribbon_state"].iloc[b]
                                sma50 = fwd["sma50"].iloc[b] if "sma50" in fwd.columns else None
    
                                if h > t2_peak_hold:
                                    t2_peak_hold = h
                                open_r = (t2_peak_hold - t2_entry) / risk_pts if risk_pts > 0 else 0.0
                                if open_r >= 2.5:
                                    dyn_active = True
                                    c_feats = engine.compute_continuation_trailer_features(fwd, b, t2_entry, t2_peak_hold, risk_pts, ribbon_spans=ribbon_spans, entry_bar=entry_bar)
                                    pred_buf = engine.predict_continuation_trailer(c_feats) if c_feats else 15.0
                                    trail_px = t2_peak_hold * (1.0 - pred_buf / 100.0)
                                    s4_span = ribbon_spans[3]
                                    e21 = float(fwd[f"ribbon_ema{s4_span}"].iloc[b]) if f"ribbon_ema{s4_span}" in fwd.columns else c
                                    shelf5 = float(fwd["low"].iloc[max(0, b - 4):b + 1].min())
                                    support_lvl = min(e21 * 0.98, shelf5 * 0.98)
                                    dyn_cand = min(trail_px, support_lvl)
                                    dyn_trail = max(dyn_trail, dyn_cand)
    
                                if l <= ur_stop:
                                    t2_stopped = True
                                    t2_exit_bar = b
                                    t2_exit_price = b_open if b_open < ur_stop else ur_stop
                                    t2_reason = "Undercut Low Stop Hit"
                                    break
                                if use_dynamic_trailer and dyn_active and dyn_trail > ur_stop and l <= dyn_trail:
                                    t2_exit_bar = b
                                    t2_exit_price = b_open if b_open < dyn_trail else dyn_trail
                                    t2_reason = "Continuation Dynamic Trailing Stop Hit"
                                    break
                                if pd.notna(s) and s == "blue":
                                    t2_exit_bar = b
                                    t2_exit_price = c
                                    t2_reason = "Ribbon Reverse Flip Exit (Blue)"
                                    break
                                if pd.notna(sma50) and c < sma50:
                                    t2_exit_bar = b
                                    t2_exit_price = c
                                    t2_reason = "50 SMA Breakdown"
                                    break
    
                        if t2_exit_bar is None:
                            t2_exit_bar = len(fwd) - 1
                            t2_exit_price = float(fwd["close"].iloc[-1])
                            t2_reason = "Active / Window End"
    
                        t2_ret = (t2_exit_price / t2_entry - 1.0) * 100.0
                        t2_r = t2_ret / t2_risk_pct if t2_risk_pct > 0 else 0.0
                        t2_track = "track_1_ur"
                        trade_2 = {
                            "has_reentry": True,
                            "track": t2_track,
                            "track_label": "Track 1: Undercut & Reclaim (U&R)",
                            "signal_date": fwd.index[ur_signal_bar].strftime("%Y-%m-%d"),
                            "entry_date": fwd.index[entry_bar].strftime("%Y-%m-%d"),
                            "entry_price": round(t2_entry, 2),
                            "stop_price": round(ur_stop, 2),
                            "risk_pct": round(t2_risk_pct, 1),
                            "cons_days": int(ur_signal_bar - t1_exit_bar),
                            "drop_from_peak": round((d1_low - ur_stop) / d1_low * 100.0, 1),
                            "exit_date": fwd.index[t2_exit_bar].strftime("%Y-%m-%d"),
                            "exit_price": round(t2_exit_price, 2),
                            "exit_reason": t2_reason,
                            "stopped_out": bool(t2_stopped),
                            "hold_days": int(t2_exit_bar - entry_bar),
                            "return_pct": round(t2_ret, 1),
                            "r_mult": round(t2_r, 2),
                            "combined_net_r": round(t1_r + t2_r, 2),
                            "ribbon_spans": list(ribbon_spans),
                            "ml_prob": round(ur_pred["prob_win"], 3),
                            "ml_qualified": bool(ur_pred["is_qualified"]),
                            "dynamic_trailer_active": bool(dyn_active),
                            "dynamic_trailer_stop": round(dyn_trail, 2) if dyn_active else None,
                        }
    
        # Track 2 Evaluation: Corrected Dynamic Base Breakout / Intermediate Ribbon (8, 12, 16, 21)
        # Evaluated if Track 1 did not take a trade
        if not trade_2["has_reentry"]:
            seen_cons = False
            reentry_signal_bar = None
            cons_low = float(fwd["low"].iloc[t1_exit_bar])
            curr_peak = t1_peak
    
            search_end = min(len(fwd), t1_exit_bar + 66)
            for b in range(t1_exit_bar, search_end):
                l = float(fwd["low"].iloc[b])
                h = float(fwd["high"].iloc[b])
                c = float(fwd["close"].iloc[b])
                s = fwd["ribbon_state"].iloc[b]
    
                # Dynamic peak-to-trough anchor fix:
                # Reset cons_low dynamically whenever a new peak is reached
                if h > curr_peak:
                    curr_peak = h
                    cons_low = l
                elif l < cons_low:
                    cons_low = l
    
                if pd.notna(s) and s in ["blue", "gray"]:
                    seen_cons = True
    
                pullback_pct = (curr_peak - cons_low) / curr_peak * 100.0 if curr_peak > 0 else 0.0
    
                # Trigger 1: Classic Yellow Flip after Blue/Gray consolidation
                if seen_cons and b > t1_exit_bar and pd.notna(s) and s == "yellow":
                    reentry_signal_bar = b
                    break
    
                # Trigger 2: Persistent Yellow Shallow Pullback Re-entry (>=5% pullback, 5D high breakout or EMA8 reclaim)
                if not seen_cons and b > t1_exit_bar + 2 and pullback_pct >= 5.0 and pd.notna(s) and s == "yellow":
                    prev_5d_high = float(fwd["high"].iloc[max(0, b - 5):b].max())
                    s1_span = ribbon_spans[0]
                    ema8 = float(fwd[f"ribbon_ema{s1_span}"].iloc[b]) if f"ribbon_ema{s1_span}" in fwd.columns else None
                    prev_c = float(fwd["close"].iloc[b - 1])
                    prev_ema8 = float(fwd[f"ribbon_ema{s1_span}"].iloc[b - 1]) if f"ribbon_ema{s1_span}" in fwd.columns else None
    
                    reclaimed_ema8 = (ema8 is not None and prev_ema8 is not None and prev_c <= prev_ema8 and c > ema8)
                    broke_5d_high = c > prev_5d_high
    
                    if broke_5d_high or reclaimed_ema8:
                        reentry_signal_bar = b
                        break
    
            if reentry_signal_bar is not None:
                c_sig = float(fwd["close"].iloc[reentry_signal_bar])
                sma50_sig = fwd["sma50"].iloc[reentry_signal_bar] if "sma50" in fwd.columns else None
                held_50 = pd.isna(sma50_sig) or c_sig >= sma50_sig
                elapsed_days = int(reentry_signal_bar - t1_exit_bar)
                allowed_cons = (elapsed_days <= 65 if held_50 else elapsed_days <= 45)
    
                if allowed_cons:
                    drop_from_peak = (curr_peak - cons_low) / curr_peak * 100.0 if curr_peak > 0 else 0.0
                    # Retracement gate: pullback low not more than 55% from peak (allows 50% + buffer)
                    if drop_from_peak <= 55.0:
                        swing5_low = float(fwd["low"].iloc[max(0, reentry_signal_bar - 4):reentry_signal_bar + 1].min())
                        t2_stop = round(swing5_low, 2)
                        entry_bar = reentry_signal_bar + 1
    
                        if entry_bar < len(fwd):
                            t2_entry = float(fwd["open"].iloc[entry_bar])
                            t2_risk_pct = (t2_entry - t2_stop) / t2_entry * 100.0
    
                            if 1.0 <= t2_risk_pct <= 35.0:
                                t2_stopped = False
                                t2_exit_price = None
                                dyn_active = False
                                dyn_trail = t2_stop

                                # Zero-lookahead Day 1 check on entry bar itself
                                day1_low = float(fwd["low"].iloc[entry_bar])
                                day1_open = float(fwd["open"].iloc[entry_bar])
                                if day1_low <= t2_stop:
                                    t2_stopped = True
                                    t2_exit_bar = entry_bar
                                    t2_exit_price = day1_open if day1_open < t2_stop else t2_stop
                                    t2_reason = "Swing Low Stop Hit (Day 1)"
                                else:
                                    t2_peak_hold = t2_entry
                                    risk_pts = t2_entry - t2_stop
    
                                    for b in range(entry_bar + 1, len(fwd)):
                                        c = float(fwd["close"].iloc[b])
                                        l = float(fwd["low"].iloc[b])
                                        h = float(fwd["high"].iloc[b])
                                        b_open = float(fwd["open"].iloc[b])
                                        s = fwd["ribbon_state"].iloc[b]
                                        sma50 = fwd["sma50"].iloc[b] if "sma50" in fwd.columns else None
    
                                        if h > t2_peak_hold:
                                            t2_peak_hold = h
                                        open_r = (t2_peak_hold - t2_entry) / risk_pts if risk_pts > 0 else 0.0
                                        if open_r >= 2.5:
                                            dyn_active = True
                                            c_feats = engine.compute_continuation_trailer_features(fwd, b, t2_entry, t2_peak_hold, risk_pts, ribbon_spans=ribbon_spans, entry_bar=entry_bar)
                                            pred_buf = engine.predict_continuation_trailer(c_feats) if c_feats else 15.0
                                            trail_px = t2_peak_hold * (1.0 - pred_buf / 100.0)
                                            s4_span = ribbon_spans[3]
                                            e21 = float(fwd[f"ribbon_ema{s4_span}"].iloc[b]) if f"ribbon_ema{s4_span}" in fwd.columns else c
                                            shelf5 = float(fwd["low"].iloc[max(0, b - 4):b + 1].min())
                                            support_lvl = min(e21 * 0.98, shelf5 * 0.98)
                                            dyn_cand = min(trail_px, support_lvl)
                                            dyn_trail = max(dyn_trail, dyn_cand)
    
                                        if l <= t2_stop:
                                            t2_stopped = True
                                            t2_exit_bar = b
                                            t2_exit_price = b_open if b_open < t2_stop else t2_stop
                                            t2_reason = "Swing Low Stop Hit"
                                            break
                                        if use_dynamic_trailer and dyn_active and dyn_trail > t2_stop and l <= dyn_trail:
                                            t2_exit_bar = b
                                            t2_exit_price = b_open if b_open < dyn_trail else dyn_trail
                                            t2_reason = "Continuation Dynamic Trailing Stop Hit"
                                            break
                                        if pd.notna(s) and s == "blue":
                                            t2_exit_bar = b
                                            t2_exit_price = c
                                            t2_reason = "Ribbon Reverse Flip Exit (Blue)"
                                            break
                                        if pd.notna(sma50) and c < sma50:
                                            t2_exit_bar = b
                                            t2_exit_price = c
                                            t2_reason = "50 SMA Breakdown"
                                            break
    
                                if t2_exit_bar is None:
                                    t2_exit_bar = len(fwd) - 1
                                    t2_exit_price = float(fwd["close"].iloc[-1])
                                    t2_reason = "Active / Window End"
    
                                t2_ret = (t2_exit_price / t2_entry - 1.0) * 100.0
                                t2_r = t2_ret / t2_risk_pct if t2_risk_pct > 0 else 0.0
                                t2_track = "track_2_ribbon"
    
                                trade_2 = {
                                    "has_reentry": True,
                                    "track": t2_track,
                                    "track_label": "Track 2: Intermediate Ribbon Breakout",
                                    "signal_date": fwd.index[reentry_signal_bar].strftime("%Y-%m-%d"),
                                    "entry_date": fwd.index[entry_bar].strftime("%Y-%m-%d"),
                                    "entry_price": round(t2_entry, 2),
                                    "stop_price": round(t2_stop, 2),
                                    "risk_pct": round(t2_risk_pct, 1),
                                    "cons_days": elapsed_days,
                                    "drop_from_peak": round(drop_from_peak, 1),
                                    "exit_date": fwd.index[t2_exit_bar].strftime("%Y-%m-%d"),
                                    "exit_price": round(t2_exit_price, 2),
                                    "exit_reason": t2_reason,
                                    "stopped_out": bool(t2_stopped),
                                    "hold_days": int(t2_exit_bar - entry_bar),
                                    "return_pct": round(t2_ret, 1),
                                    "r_mult": round(t2_r, 2),
                                    "combined_net_r": round(t1_r + t2_r, 2),
                                    "ribbon_spans": list(ribbon_spans),
                                    "ml_prob": None,
                                    "ml_qualified": True,
                                    "dynamic_trailer_active": bool(dyn_active),
                                    "dynamic_trailer_stop": round(dyn_trail, 2) if dyn_active else None,
                                }
    
        # Trade 3: Leg 3 (Subsequent 3rd Yellow Flip / Continuation Runner)
        trade_3 = {"has_reentry": False}
        if trade_2.get("has_reentry") and t2_exit_bar is not None and t2_exit_bar < len(fwd) - 10:
            t2_entry_idx = entry_bar
            t2_highs = fwd["high"].iloc[t2_entry_idx:t2_exit_bar + 1]
            t2_peak = float(t2_highs.max())
            peak_offset = int(np.argmax(t2_highs.values))
            peak_bar = t2_entry_idx + peak_offset
            cons_low_3 = float(fwd["low"].iloc[peak_bar:t2_exit_bar + 1].min())
    
            seen_cons_3 = False
            reentry_signal_3 = None
    
            search_end_3 = min(len(fwd), t2_exit_bar + 66)
            for b in range(t2_exit_bar, search_end_3):
                l = float(fwd["low"].iloc[b]); h = float(fwd["high"].iloc[b]); c = float(fwd["close"].iloc[b]); s = fwd["ribbon_state"].iloc[b]
                if h > t2_peak:
                    t2_peak = h
                    cons_low_3 = l
                elif l < cons_low_3:
                    cons_low_3 = l
    
                if pd.notna(s) and s in ["blue", "gray"]:
                    seen_cons_3 = True
    
                pullback_3 = (t2_peak - cons_low_3) / t2_peak * 100.0 if t2_peak > 0 else 0.0
    
                if seen_cons_3 and b > t2_exit_bar and pd.notna(s) and s == "yellow":
                    reentry_signal_3 = b; break
    
                if not seen_cons_3 and b > t2_exit_bar + 2 and pullback_3 >= 5.0 and pd.notna(s) and s == "yellow":
                    prev_5d_high_3 = float(fwd["high"].iloc[max(0, b - 5):b].max())
                    s1_span = ribbon_spans[0]
                    ema8_3 = float(fwd[f"ribbon_ema{s1_span}"].iloc[b]) if f"ribbon_ema{s1_span}" in fwd.columns else None
                    prev_c_3 = float(fwd["close"].iloc[b - 1])
                    prev_ema8_3 = float(fwd[f"ribbon_ema{s1_span}"].iloc[b - 1]) if f"ribbon_ema{s1_span}" in fwd.columns else None
                    if (ema8_3 and prev_ema8_3 and prev_c_3 <= prev_ema8_3 and c > ema8_3) or (c > prev_5d_high_3):
                        reentry_signal_3 = b; break
    
            if reentry_signal_3 is not None:
                c_sig_3 = float(fwd["close"].iloc[reentry_signal_3])
                sma50_sig_3 = fwd["sma50"].iloc[reentry_signal_3] if "sma50" in fwd.columns else None
                held_50_3 = pd.isna(sma50_sig_3) or c_sig_3 >= sma50_sig_3
                elapsed_days_3 = int(reentry_signal_3 - t2_exit_bar)
                allowed_cons_3 = (elapsed_days_3 <= 65 if held_50_3 else elapsed_days_3 <= 45)
    
                if allowed_cons_3:
                    drop_3 = (t2_peak - cons_low_3) / t2_peak * 100.0 if t2_peak > 0 else 0.0
                    if drop_3 <= 55.0:
                        swing5_3 = float(fwd["low"].iloc[max(0, reentry_signal_3 - 4):reentry_signal_3 + 1].min())
                        entry_bar_3 = reentry_signal_3 + 1
                        if entry_bar_3 < len(fwd):
                            t3_entry = float(fwd["open"].iloc[entry_bar_3])
                            t3_risk_pct = (t3_entry - swing5_3) / t3_entry * 100.0
                            if 1.0 <= t3_risk_pct <= 35.0:
                                t3_stopped = False; t3_exit_bar = None; t3_exit_price = None
                                dyn_active_3 = False
                                dyn_trail_3 = swing5_3

                                day1_low_3 = float(fwd["low"].iloc[entry_bar_3])
                                day1_open_3 = float(fwd["open"].iloc[entry_bar_3])
                                if day1_low_3 <= swing5_3:
                                    t3_stopped = True
                                    t3_exit_bar = entry_bar_3
                                    t3_exit_price = day1_open_3 if day1_open_3 < swing5_3 else swing5_3
                                    t3_reason = "Swing Low Stop Hit (Day 1)"
                                else:
                                    t3_peak_hold = t3_entry
                                    risk3_pts = t3_entry - swing5_3
    
                                    for b in range(entry_bar_3 + 1, len(fwd)):
                                        c = float(fwd["close"].iloc[b])
                                        l = float(fwd["low"].iloc[b])
                                        h = float(fwd["high"].iloc[b])
                                        b_open = float(fwd["open"].iloc[b])
                                        s = fwd["ribbon_state"].iloc[b]
                                        sma50 = fwd["sma50"].iloc[b] if "sma50" in fwd.columns else None
    
                                        if h > t3_peak_hold:
                                            t3_peak_hold = h
                                        open_r_3 = (t3_peak_hold - t3_entry) / risk3_pts if risk3_pts > 0 else 0.0
                                        if open_r_3 >= 2.5:
                                            dyn_active_3 = True
                                            c_feats_3 = engine.compute_continuation_trailer_features(fwd, b, t3_entry, t3_peak_hold, risk3_pts, ribbon_spans=ribbon_spans, entry_bar=entry_bar_3)
                                            pred_buf_3 = engine.predict_continuation_trailer(c_feats_3) if c_feats_3 else 15.0
                                            trail_px_3 = t3_peak_hold * (1.0 - pred_buf_3 / 100.0)
                                            s4_span = ribbon_spans[3]
                                            e21_3 = float(fwd[f"ribbon_ema{s4_span}"].iloc[b]) if f"ribbon_ema{s4_span}" in fwd.columns else c
                                            shelf5_3 = float(fwd["low"].iloc[max(0, b - 4):b + 1].min())
                                            support_lvl_3 = min(e21_3 * 0.98, shelf5_3 * 0.98)
                                            dyn_cand_3 = min(trail_px_3, support_lvl_3)
                                            dyn_trail_3 = max(dyn_trail_3, dyn_cand_3)
    
                                        if l <= swing5_3:
                                            t3_stopped = True; t3_exit_bar = b; t3_exit_price = b_open if b_open < swing5_3 else swing5_3; t3_reason = "Swing Low Stop Hit"; break
                                        if use_dynamic_trailer and dyn_active_3 and dyn_trail_3 > swing5_3 and l <= dyn_trail_3:
                                            t3_exit_bar = b; t3_exit_price = b_open if b_open < dyn_trail_3 else dyn_trail_3; t3_reason = "Continuation Dynamic Trailing Stop Hit"; break
                                        if pd.notna(s) and s == "blue":
                                            t3_exit_bar = b; t3_exit_price = c; t3_reason = "Ribbon Reverse Flip Exit (Blue)"; break
                                        if pd.notna(sma50) and c < sma50:
                                            t3_exit_bar = b; t3_exit_price = c; t3_reason = "50 SMA Breakdown"; break
    
                                if t3_exit_bar is None:
                                    t3_exit_bar = len(fwd) - 1; t3_exit_price = float(fwd["close"].iloc[-1]); t3_reason = "Active / Window End"
                                t3_ret = (t3_exit_price / t3_entry - 1.0) * 100.0
                                t3_r = t3_ret / t3_risk_pct if t3_risk_pct > 0 else 0.0
                                trade_3 = {
                                    "has_reentry": True,
                                    "track": "track_2_ribbon",
                                    "track_label": "Track 2: Intermediate Ribbon Leg 3",
                                    "signal_date": fwd.index[reentry_signal_3].strftime("%Y-%m-%d"),
                                    "entry_date": fwd.index[entry_bar_3].strftime("%Y-%m-%d"),
                                    "entry_price": round(t3_entry, 2),
                                    "stop_price": round(swing5_3, 2),
                                    "risk_pct": round(t3_risk_pct, 1),
                                    "cons_days": elapsed_days_3,
                                    "drop_from_peak": round(drop_3, 1),
                                    "exit_date": fwd.index[t3_exit_bar].strftime("%Y-%m-%d"),
                                    "exit_price": round(t3_exit_price, 2),
                                    "exit_reason": t3_reason,
                                    "stopped_out": bool(t3_stopped),
                                    "hold_days": int(t3_exit_bar - entry_bar_3),
                                    "return_pct": round(t3_ret, 1),
                                    "r_mult": round(t3_r, 2),
                                    "combined_net_r": round(t1_r + t2_r + t3_r, 2),
                                    "ribbon_spans": list(ribbon_spans),
                                    "dynamic_trailer_active": bool(dyn_active_3),
                                    "dynamic_trailer_stop": round(dyn_trail_3, 2) if dyn_active_3 else None,
                                }

    ai_scores = {}
    if ev_row:
        ai_scores["ml_50"] = float(ev_row.get("ml_50", 0)) if pd.notna(ev_row.get("ml_50")) else None
        ai_scores["ml_100"] = float(ev_row.get("ml_100", 0)) if pd.notna(ev_row.get("ml_100")) else None
        ai_scores["ml_150"] = float(ev_row.get("ml_150", 0)) if pd.notna(ev_row.get("ml_150")) else None
        ai_scores["ml_200"] = float(ev_row.get("ml_200", 0)) if pd.notna(ev_row.get("ml_200")) else None
        ai_scores["is_toxic"] = bool(ev_row.get("is_toxic", False))
        ai_scores["dynamic_stop_loss_pct"] = float(ev_row.get("dynamic_stop_loss_pct", 0.0)) if pd.notna(ev_row.get("dynamic_stop_loss_pct")) else None
        ai_scores["forward_mfe_20d"] = float(ev_row.get("forward_mfe_20d", 0.0)) if pd.notna(ev_row.get("forward_mfe_20d")) else None
        ai_scores["forward_mae_20d"] = float(ev_row.get("forward_mae_20d", 0.0)) if pd.notna(ev_row.get("forward_mae_20d")) else None
        ai_scores["prob_mfe_first"] = float(ev_row.get("prob_mfe_first", 0.0)) if pd.notna(ev_row.get("prob_mfe_first")) else None
        ai_scores["prob_barrier_2r"] = float(ev_row.get("prob_barrier_2r", 0.0)) if pd.notna(ev_row.get("prob_barrier_2r")) else None

    if ai_scores.get("forward_mfe_20d") is None or ai_scores.get("prob_mfe_first") is None or ai_scores.get("prob_barrier_2r") is None:
        try:
            from ep_ml_engine import engine
            t_offset = min(pos + 5, len(d) - 1)
            feats = engine.compute_rolling_features(sym, pos, t_offset, df=d, allow_stopped=True)
            if feats:
                exc = engine.predict_forward_excursion(feats)
                ai_scores["forward_mfe_20d"] = exc.get("pred_mfe_20d")
                ai_scores["forward_mae_20d"] = exc.get("pred_mae_20d")
                ai_scores["prob_mfe_first"] = exc.get("prob_mfe_first")
                ai_scores["prob_barrier_2r"] = exc.get("prob_barrier_2r")
        except Exception:
            pass

    return {
        "ai_scores": ai_scores,
        "sector_theme": {
            "sector": sec, "theme": thm,
            "sec_m1_pctile": round(sec_m1, 1) if sec_m1 is not None else None,
            "sec_m3_pctile": round(sec_m3, 1) if sec_m3 is not None else None,
            "thm_m1_pctile": round(thm_m1, 1) if thm_m1 is not None else None,
            "macro_diag": macro_diag, "macro_desc": macro_desc, "macro_status": macro_status
        },
        "windows": {"w1": w1, "w2": w2, "w3": w3, "w4": w4},
        "trade_1": trade_1,
        "trade_2": trade_2,
        "trade_3": trade_3,
        "catalyst": ep_catalyst_enricher.get_catalyst_dossier(sym, date_str, sector=sec, theme=thm)
    }

import ep_predictor

@app.route("/api/predict_history")
def api_predict_history():
    sym = request.args.get("sym")
    date_str = request.args.get("date")
    
    df = get_df()
    if df.empty:
        return jsonify({"error": "No data"})
        
    row = df[(df["symbol"] == sym) & (df["date"] == date_str)]
    if row.empty:
        return jsonify({"error": "Event not found"})
        
    features = row.iloc[0].fillna(0).to_dict()
    
    # Generate a mocked 20-day historical evolution for the UI
    # In a real rigorous historical sim, we'd step through the actual OHLC bars and check if 5D held, etc.
    # Here we can just simulate the progression based on the static data we know (e.g. if it held 5d, we activate it on day 5).
    
    history = []
    for day in range(1, 21):
        f_copy = dict(features)
        f_copy["days_since_ep"] = day
        # Dynamically set breached_d1_low_5d for the simulation
        if day < 5:
            # We don't know if it holds 5D yet until day 5
            f_copy["breached_d1_low_5d"] = True 
        else:
            # Day 5 and beyond, we use the actual historical outcome
            pass 
            
        pred = ep_predictor.get_predictions(f_copy)
        
        history.append({
            "day": f"Day {day}",
            "archetype": pred["archetype"],
            "prob_100": pred["prob_hit_100"],
            "prob_consol": pred["prob_consolidation"],
            "alerts": pred["alerts"]
        })
        
    return jsonify({"history": history})


@app.route("/api/ml_rolling")
def api_ml_rolling():
    sym = request.args.get("symbol")
    event_date = request.args.get("event_date")
    days_forward = int(request.args.get("days_forward", "5"))
    from ep_ml_engine import engine
    import datastore
    bars = datastore.load_bars(sym)
    if bars is None or event_date not in bars.index: return jsonify({"error": "No bars"})
    d1_idx = bars.index.get_loc(event_date)
    t_idx = d1_idx + days_forward
    features = engine.compute_rolling_features(sym, d1_idx, t_idx, df=bars, allow_stopped=True)
    if not features: return jsonify({"error": "Out of range"})
    probs = engine.predict_rolling(features)
    is_stopped = bool(features.get("is_stopped_out", False))
    return jsonify({"probs": probs, "is_stopped": is_stopped})

def compute_daily_exhaustion(d: pd.DataFrame, pos: int, max_bars: int = 120) -> dict:
    from ep_ml_engine import engine
    if not hasattr(engine, 'exhaustion_classifier') or not engine.exhaustion_classifier:
        return {}
    try:
        scaler_cols = list(engine.exhaustion_classifier.named_steps["scaler"].feature_names_in_)
        d1_idx = pos
        d1_close = float(d["close"].iloc[d1_idx])
        d1_low = float(d["low"].iloc[d1_idx])
        risk1_pts = max(d1_close * 0.05, d1_close - d1_low)
        adr_val = float(d["adr_pts"].iloc[d1_idx]) if "adr_pts" in d.columns and pd.notna(d["adr_pts"].iloc[d1_idx]) else (d1_close * 0.05)
        if adr_val <= 0: adr_val = d1_close * 0.05

        import trendlab
        records = []
        dates = []
        last_tl_data = (0.0, 0.0, 2.0, 1.0)
        n_bars = min(max_bars, len(d) - pos)

        stopped_flags = []
        for i in range(n_bars):
            t_idx = pos + i
            t_close = float(d["close"].iloc[t_idx])
            t_date = str(d.index[t_idx].date())
            dates.append(t_date)

            is_stopped = bool(d["low"].iloc[d1_idx:t_idx+1].min() < d1_low)
            stopped_flags.append(is_stopped)

            days_since_ep = i
            ret_since_ep = (t_close - d1_close) / d1_close
            peak_so_far = float(d["high"].iloc[d1_idx:t_idx+1].max())
            unrealized_r = (peak_so_far - d1_close) / risk1_pts
            gain_adr = (peak_so_far - d1_close) / adr_val
            drawdown_from_peak = (t_close - peak_so_far) / peak_so_far * 100.0 if peak_so_far > 0 else 0.0

            ema10_t = float(d["ema10"].iloc[t_idx]) if "ema10" in d.columns else t_close
            ema20_t = float(d["ema20"].iloc[t_idx]) if "ema20" in d.columns else t_close
            sma50_t = float(d["sma50"].iloc[t_idx]) if "sma50" in d.columns else t_close
            dist_10ema = (t_close - ema10_t) / ema10_t if ema10_t > 0 else 0.0
            dist_20ema = (t_close - ema20_t) / ema20_t if ema20_t > 0 else 0.0
            dist_50sma = (t_close - sma50_t) / sma50_t if sma50_t > 0 else 0.0
            rvol_t = float(d["rvol"].iloc[t_idx]) if "rvol" in d.columns else 1.0

            if i % 3 == 0 or i == 0:
                lookback = d.iloc[max(0, t_idx-250):t_idx+1]
                r = trendlab._compute(lookback)
                pidx = r["pidx"]
                pconf = r["pconf"]
                pprice = r["pprice"]
                ptype = r["ptype"]
                v_mask = [k for k in range(len(pidx)) if pconf[k] <= len(lookback) - 1]
                v_pidx = [pidx[k] for k in v_mask]
                v_pprice = [pprice[k] for k in v_mask]
                v_ptype = [ptype[k] for k in v_mask]

                last_swing_retrace = 0.0
                mean_swing_retrace = 0.0
                up_vol = 0.0
                dn_vol = 0.0
                rvol_at_pivot_high = rvol_t
                if len(v_pidx) >= 2:
                    retrace_vals = []
                    for k in range(1, len(v_pidx)):
                        p_start = v_pidx[k - 1]
                        p_end = v_pidx[k]
                        leg_v = float(lookback["volume"].iloc[p_start:p_end + 1].sum())
                        if v_ptype[k] == trendlab.PIVOT_HIGH:
                            up_vol += leg_v
                        else:
                            dn_vol += leg_v
                            h_px = v_pprice[k - 1]
                            l_px = v_pprice[k]
                            if k >= 2:
                                prev_l_px = v_pprice[k - 2]
                                if h_px > prev_l_px:
                                    retrace_vals.append((h_px - l_px) / (h_px - prev_l_px))
                    if retrace_vals:
                        last_swing_retrace = float(retrace_vals[-1])
                        mean_swing_retrace = float(np.mean(retrace_vals))
                swing_vol_ratio = (up_vol / (dn_vol + 1.0)) if dn_vol > 0 else 2.0
                last_tl_data = (last_swing_retrace, mean_swing_retrace, swing_vol_ratio, rvol_at_pivot_high)
            else:
                last_swing_retrace, mean_swing_retrace, swing_vol_ratio, rvol_at_pivot_high = last_tl_data

            sub_df = d.iloc[max(0, t_idx-10):t_idx+1]
            sub_c = sub_df["close"].to_numpy(dtype=float)
            sub_o = sub_df["open"].to_numpy(dtype=float)
            sub_e10 = sub_df["ema10"].to_numpy(dtype=float) if "ema10" in sub_df.columns else sub_c

            consecutive_gaps = 0
            for j in range(len(sub_c)-1, 0, -1):
                if sub_o[j] > sub_c[j-1]: consecutive_gaps += 1
                else: break

            gap_count_5d = 0
            if len(sub_c) >= 6:
                for j in range(len(sub_c)-5, len(sub_c)):
                    if sub_o[j] > sub_c[j-1]: gap_count_5d += 1

            parabolic_bars = int(np.sum(sub_c > sub_e10))
            thrust_accel = float((sub_c[-1] - sub_c[0]) / sub_c[0]) if len(sub_c) > 0 and sub_c[0] > 0 else 0.0

            records.append({
                "feature_days_since_ep": days_since_ep,
                "feature_ret_since_ep": ret_since_ep,
                "feature_unrealized_r": unrealized_r,
                "feature_gain_adr": gain_adr,
                "feature_drawdown_from_peak": drawdown_from_peak,
                "feature_dist_10ema": dist_10ema,
                "feature_dist_20ema": dist_20ema,
                "feature_dist_50sma": dist_50sma,
                "feature_rvol": rvol_t,
                "feature_rvol_pivot_high": rvol_at_pivot_high,
                "feature_last_swing_retrace": last_swing_retrace,
                "feature_mean_swing_retrace": mean_swing_retrace,
                "feature_swing_vol_ratio": swing_vol_ratio,
                "feature_parabolic_bars": parabolic_bars,
                "feature_thrust_accel": thrust_accel,
                "feature_consecutive_gaps": consecutive_gaps,
                "feature_gap_count_5d": gap_count_5d,
                "feature_gap_pct": float(d["gap_pct"].iloc[d1_idx]) if "gap_pct" in d.columns else 0.0,
                "feature_close_pos": float(d["close_pos"].iloc[d1_idx]) if "close_pos" in d.columns else 0.5,
                "feature_is_novel_vol_9m": 1,
                "feature_is_blue_sky": 1,
                "feature_dist_to_overhead_pct": 1.0
            })

        if records:
            df_batch = pd.DataFrame(records).reindex(columns=scaler_cols, fill_value=0.0)
            probs = engine.exhaustion_classifier.predict_proba(df_batch)[:, 1]
        else:
            probs = []

        result_map = {}
        for idx in range(len(records)):
            d_str = dates[idx]
            p = float(probs[idx])
            lvl = "Low" if p < 0.20 else ("Elevated" if p < 0.35 else ("High" if p < 0.50 else "🚨 Climax"))
            result_map[d_str] = {
                "prob": round(p, 3),
                "pct": round(p * 100.0, 1),
                "level": lvl,
                "is_stopped": stopped_flags[idx],
            }

        return result_map
    except Exception as e:
        return {}

@app.route("/api/chart")

def api_chart():
    sym = request.args.get("symbol", "").upper()
    date_str = request.args.get("date", "")
    if not sym or not date_str:
        return jsonify({"error": "Missing symbol or date"}), 400

    raw = datastore.load_bars(sym)
    if raw is None or len(raw) == 0:
        return jsonify({"error": "No bars for symbol"}), 404

    # Run indicators and full-series Larsson calculation
    d = indicators.add_indicators(raw)
    d = scanner_core.calc_larssson_line(d)
    if d is None or len(d) == 0:
        return jsonify({"error": "Failed to enrich bars"}), 500

    # Locate event date
    ts = pd.Timestamp(date_str)
    if ts not in d.index:
        pos = d.index.searchsorted(ts)
        if pos >= len(d):
            pos = len(d) - 1
    else:
        pos = d.index.get_loc(ts)

    try:
        larsson_fastest = int(request.args.get("larsson_fastest", "8"))
    except (ValueError, TypeError):
        larsson_fastest = 8
    larsson_fastest = max(2, min(100, larsson_fastest))

    if larsson_fastest == 32:
        larsson_spans = (32, 35, 50, 58)
    elif larsson_fastest <= 20:
        s1 = larsson_fastest
        s2 = int(round(larsson_fastest * 1.5))
        s3 = int(round(larsson_fastest * 2.0))
        s4 = int(round(larsson_fastest * 2.625))
        larsson_spans = (s1, s2, s3, s4)
    else:
        s1 = larsson_fastest
        s2 = int(round(larsson_fastest * 35.0 / 32.0))
        s3 = int(round(larsson_fastest * 50.0 / 32.0))
        s4 = int(round(larsson_fastest * 58.0 / 32.0))
        larsson_spans = (s1, s2, s3, s4)

    s1, s2, s3, s4 = larsson_spans
    e1 = scanner_core._pine_ema(d['close'], s1)
    e2 = scanner_core._pine_ema(d['close'], s2)
    e3 = scanner_core._pine_ema(d['close'], s3)
    e4 = scanner_core._pine_ema(d['close'], s4)
    ema10_s = scanner_core._pine_ema(d['close'], 10)

    bullish = (e1 >= e2) & (e2 >= e3) & (e3 >= e4)
    bearish = (e1 < e2) & (e2 < e3) & (e3 < e4)
    valid_l = e1.notna() & e2.notna() & e3.notna() & e4.notna()

    l_state = pd.Series('gray', index=d.index)
    l_state[valid_l & bullish] = 'yellow'
    l_state[valid_l & bearish] = 'blue'

    sub = d  # Load all historical bars from inception so user has full history
    vol_sma20 = d["volume"].rolling(20).mean()
    adr_pts_14 = (d["high"] - d["low"]).rolling(14).mean()
    adr_pct_14 = ((d["high"] / d["low"] - 1.0).rolling(14).mean() * 100.0)
    bars = []
    volume = []
    vol_ma20 = []
    ema10 = []
    ema20 = []
    sma50 = []
    larsson = []
    adr14_map = {}

    for i, (idx, r) in enumerate(sub.iterrows()):
        t = idx.strftime("%Y-%m-%d")
        o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        v = float(r["volume"]) if pd.notna(r["volume"]) else 0
        bars.append({"time": t, "open": o, "high": h, "low": l, "close": c})
        if pd.notna(adr_pts_14.iloc[i]):
            adr14_map[t] = {
                "pts": round(float(adr_pts_14.iloc[i]), 2),
                "pct": round(float(adr_pct_14.iloc[i]), 2)
            }
        volume.append({"time": t, "value": v, "color": "rgba(16,185,129,0.55)" if c >= o else "rgba(239,68,68,0.55)"})
        if pd.notna(vol_sma20.iloc[i]):
            vol_ma20.append({"time": t, "value": round(float(vol_sma20.iloc[i]), 0)})
        if "ema20" in r and pd.notna(r["ema20"]):
            ema20.append({"time": t, "value": round(float(r["ema20"]), 2)})
        if "sma50" in r and pd.notna(r["sma50"]):
            sma50.append({"time": t, "value": round(float(r["sma50"]), 2)})
        if pd.notna(ema10_s.iloc[i]):
            ema10.append({"time": t, "value": round(float(ema10_s.iloc[i]), 2)})
        f_val = round(float(e1.iloc[i]), 2) if pd.notna(e1.iloc[i]) else None
        s_val = round(float(e4.iloc[i]), 2) if pd.notna(e4.iloc[i]) else None
        larsson.append({
            "time": t,
            "fast": f_val,
            "slow": s_val,
            "value": f_val,
            "state": str(l_state.iloc[i])
        })

    ev_row_bar = d.iloc[pos]
    level = round(float(ev_row_bar["low"]), 2)
    trigger = round(float(ev_row_bar["high"]), 2)

    df = get_df()
    ev_row_dict = None
    ticker_history = []
    if not df.empty:
        matches = df[(df["symbol"] == sym) & (df["date"] == date_str)]
        if not matches.empty:
            ev_row_dict = matches.iloc[0].to_dict()

        # Extract all historical valid EP events for this ticker across history (unfiltered)
        def _calc_disqualifications(h_row):
            reasons = []
            g = round(float(h_row.get("gap_pct", 0.0)), 1)
            rv = round(float(h_row.get("rvol", 0.0)), 1)
            cp = round(float(h_row.get("close_pos", 0.0)), 2)
            v48 = bool(h_row.get("violated_48h", False))
            pg_pct = round(float(h_row.get("prev_day_gap_pct", 0.0)), 1) if pd.notna(h_row.get("prev_day_gap_pct")) else 0.0
            adr = round(float(h_row.get("adr_pct", 5.0)), 1) if pd.notna(h_row.get("adr_pct")) else 5.0
            pg = bool(h_row.get("prev_day_gap_up", False))
            ml = round(float(h_row.get("ml_50", 0.0)), 3) if pd.notna(h_row.get("ml_50")) else None
            st = str(h_row.get("subtype", "ep"))

            if v48:
                reasons.append("Violated 48H Gate")
            if g < 8.0 and st != "dre":
                reasons.append(f"Sub-8% Gap (+{g:.1f}%)")
            if rv < 2.0:
                reasons.append(f"Low RVOL ({rv:.1f}x)")
            if cp < 0.65 and st != "dre":
                reasons.append(f"Weak Close Pos ({cp:.2f})")
            if pg:
                reasons.append(f"Prior Day Gap Up (+{pg_pct:.1f}% > 0.33×ADR)")
            if ml is not None and ml < 0.20:
                reasons.append(f"Low V2 Conviction ({ml*100:.0f}%)")
            if bool(h_row.get("is_mechanical_volume_date", False)) and g < 8.0:
                cal_anom = h_row.get("calendar_anomaly") or "Mechanical Volume Anomaly"
                reasons.append(f"Volume Anomaly Date ({cal_anom})")
            if st not in ("classic", "dre", "ep9m", "bigmove"):
                reasons.append(f"Subtype: {st}")

            rs_val = float(h_row.get("rs_score", 50.0)) if pd.notna(h_row.get("rs_score")) else 50.0
            s2_val = bool(h_row.get("stage2", False)) if pd.notna(h_row.get("stage2")) else False
            d52_val = float(h_row.get("dist_52w_high", -20.0)) if pd.notna(h_row.get("dist_52w_high")) else -20.0

            rs_param = request.args.get("rs", "")
            if rs_param == "rs90_posture" or request.args.get("cond_rs90") == "1":
                if rs_val < 90.0:
                    reasons.append(f"Sub-90 RS ({int(rs_val)})")
                elif not (s2_val or d52_val >= -15.0):
                    reasons.append(f"Bottom-Fisher Posture ({d52_val:.0f}% 52W)")
            elif rs_param == "rs80_posture":
                if rs_val < 80.0:
                    reasons.append(f"Sub-80 RS ({int(rs_val)})")
                elif not (s2_val or d52_val >= -15.0):
                    reasons.append("Bottom-Fisher Posture")
            elif rs_param == "rs90" and rs_val < 90.0:
                reasons.append(f"Sub-90 RS ({int(rs_val)})")
            elif rs_param == "rs80" and rs_val < 80.0:
                reasons.append(f"Sub-80 RS ({int(rs_val)})")
            elif rs_param == "rs70" and rs_val < 70.0:
                reasons.append(f"Sub-70 RS ({int(rs_val)})")
            elif rs_param == "stage2" and not s2_val:
                reasons.append("Not Stage 2 Bullish")
            elif rs_param == "hi15" and d52_val < -15.0:
                reasons.append(f">15% From 52W High ({d52_val:.1f}%)")
            elif rs_param == "sub70" and rs_val >= 70.0:
                reasons.append(f"High RS ({int(rs_val)})")

            return reasons

        # Extract historical valid EP events for this ticker across history, respecting active filters
        t_matches = df[df["symbol"] == sym].sort_values("date", ascending=False)
        v2_filter = request.args.get("v2", "")
        if v2_filter == "20":
            t_matches = t_matches[t_matches["ml_50"] >= 0.20]
        elif v2_filter == "30":
            t_matches = t_matches[t_matches["ml_50"] >= 0.30]
        elif v2_filter == "40":
            t_matches = t_matches[t_matches["ml_50"] >= 0.40]
        elif v2_filter == "50":
            t_matches = t_matches[t_matches["ml_50"] >= 0.50]
        elif v2_filter == "sub20":
            t_matches = t_matches[t_matches["ml_50"] < 0.20]

        prev_gap = request.args.get("prev_gap", "")
        if prev_gap == "no_gap":
            if "prev_day_gap_up" in t_matches.columns:
                t_matches = t_matches[~t_matches["prev_day_gap_up"]]
            elif "prev_day_gap_pct" in t_matches.columns and "adr_pct" in t_matches.columns:
                t_matches = t_matches[t_matches["prev_day_gap_pct"] <= 0.33 * t_matches["adr_pct"]]
            elif "prev_day_gap_pct" in t_matches.columns:
                t_matches = t_matches[t_matches["prev_day_gap_pct"] <= 0.0]
        elif prev_gap == "gap_up":
            if "prev_day_gap_up" in t_matches.columns:
                t_matches = t_matches[t_matches["prev_day_gap_up"]]
            elif "prev_day_gap_pct" in t_matches.columns and "adr_pct" in t_matches.columns:
                t_matches = t_matches[t_matches["prev_day_gap_pct"] > 0.33 * t_matches["adr_pct"]]
            elif "prev_day_gap_pct" in t_matches.columns:
                t_matches = t_matches[t_matches["prev_day_gap_pct"] > 0.0]

        recent_days = request.args.get("recent_days", "")
        if recent_days:
            try:
                n_days = int(recent_days)
                if n_days > 0 and not df.empty:
                    anchor_dt = pd.to_datetime(df["date"].max())
                    cutoff_dt = (anchor_dt - pd.Timedelta(days=n_days)).strftime("%Y-%m-%d")
                    t_matches = t_matches[t_matches["date"] >= cutoff_dt]
            except (ValueError, TypeError):
                pass

        subtype_filt = request.args.get("subtype", "")
        if subtype_filt and subtype_filt != "all":
            t_matches = t_matches[t_matches["subtype"] == subtype_filt]

        cal_filter = request.args.get("calendar", "")
        if cal_filter == "clean":
            if "is_mechanical_volume_date" in t_matches.columns:
                t_matches = t_matches[(~t_matches["is_mechanical_volume_date"]) | (t_matches["gap_pct"] >= 8.0)]
        elif cal_filter == "opex":
            if "is_opex" in t_matches.columns:
                t_matches = t_matches[t_matches["is_opex"]]
        elif cal_filter == "quad":
            if "is_quad_witching" in t_matches.columns:
                t_matches = t_matches[t_matches["is_quad_witching"]]
        elif cal_filter == "russell":
            if "is_russell_recon" in t_matches.columns:
                t_matches = t_matches[t_matches["is_russell_recon"]]
        elif cal_filter == "month_end":
            if "is_month_end" in t_matches.columns and "is_quarter_end" in t_matches.columns:
                t_matches = t_matches[t_matches["is_month_end"] | t_matches["is_quarter_end"]]

        rs_filter = request.args.get("rs", "")
        if rs_filter and "rs_score" in t_matches.columns:
            if rs_filter == "rs90_posture":
                t_matches = t_matches[(t_matches["rs_score"] >= 90) & ((t_matches["stage2"] == True) | (t_matches["dist_52w_high"] >= -15.0))]
            elif rs_filter == "rs80_posture":
                t_matches = t_matches[(t_matches["rs_score"] >= 80) & ((t_matches["stage2"] == True) | (t_matches["dist_52w_high"] >= -15.0))]
            elif rs_filter == "rs90":
                t_matches = t_matches[t_matches["rs_score"] >= 90]
            elif rs_filter == "rs80":
                t_matches = t_matches[t_matches["rs_score"] >= 80]
            elif rs_filter == "rs70":
                t_matches = t_matches[t_matches["rs_score"] >= 70]
            elif rs_filter == "stage2":
                t_matches = t_matches[t_matches["stage2"] == True]
            elif rs_filter == "hi15":
                t_matches = t_matches[t_matches["dist_52w_high"] >= -15.0]
            elif rs_filter == "sub70":
                t_matches = t_matches[t_matches["rs_score"] < 70]

        for _, h_row in t_matches.iterrows():
            disquals = _calc_disqualifications(h_row)
            ticker_history.append({
                "date": str(h_row["date"]),
                "subtype": str(h_row.get("subtype", "ep")),
                "gap_pct": round(float(h_row.get("gap_pct", 0.0)), 1),
                "rvol": round(float(h_row.get("rvol", 0.0)), 1),
                "close_pos": round(float(h_row.get("close_pos", 0.0)), 2),
                "max_gain": round(float(h_row.get("max_gain", 0.0)), 1) if pd.notna(h_row.get("max_gain")) else None,
                "ret_20d": round(float(h_row.get("ret_20d", 0.0)), 1) if pd.notna(h_row.get("ret_20d")) else 0.0,
                "outcome": str(h_row.get("outcome", "")),
                "violated_48h": bool(h_row.get("violated_48h", False)),
                "adr_pct": round(float(h_row.get("adr_pct", 5.0)), 1) if pd.notna(h_row.get("adr_pct")) else 5.0,
                "prev_day_gap_pct": round(float(h_row.get("prev_day_gap_pct", 0.0)), 1) if pd.notna(h_row.get("prev_day_gap_pct")) else 0.0,
                "prev_day_gap_up": bool(h_row.get("prev_day_gap_up", False)),
                "ml_50": round(float(h_row.get("ml_50", 0.0)), 3) if pd.notna(h_row.get("ml_50")) else None,
                "is_mechanical_volume_date": bool(h_row.get("is_mechanical_volume_date", False)),
                "calendar_anomaly": str(h_row.get("calendar_anomaly", "")) if pd.notna(h_row.get("calendar_anomaly")) else None,
                "rs_score": round(float(h_row.get("rs_score", 50.0)), 1) if pd.notna(h_row.get("rs_score")) else None,
                "stage2": bool(h_row.get("stage2", False)) if pd.notna(h_row.get("stage2")) else False,
                "dist_52w_high": round(float(h_row.get("dist_52w_high", -20.0)), 1) if pd.notna(h_row.get("dist_52w_high")) else None,
                "is_qualified": bool(len(disquals) == 0),
                "matches_filters": True,
                "disqualifications": disquals,
                "primary_reason": disquals[0] if disquals else None
            })

        filtered_dates = set(t["date"] for t in ticker_history)
        all_ticker_events = []
        for _, h_row in df[df["symbol"] == sym].sort_values("date", ascending=False).iterrows():
            h_date = str(h_row["date"])
            disquals = _calc_disqualifications(h_row)
            matches_filt = (h_date in filtered_dates)
            if not matches_filt and len(disquals) == 0:
                disquals.append("Outside Active Filter")
            all_ticker_events.append({
                "date": h_date,
                "subtype": str(h_row.get("subtype", "ep")),
                "gap_pct": round(float(h_row.get("gap_pct", 0.0)), 1),
                "rvol": round(float(h_row.get("rvol", 0.0)), 1),
                "close_pos": round(float(h_row.get("close_pos", 0.0)), 2),
                "max_gain": round(float(h_row.get("max_gain", 0.0)), 1) if pd.notna(h_row.get("max_gain")) else None,
                "ret_20d": round(float(h_row.get("ret_20d", 0.0)), 1) if pd.notna(h_row.get("ret_20d")) else 0.0,
                "outcome": str(h_row.get("outcome", "")),
                "violated_48h": bool(h_row.get("violated_48h", False)),
                "adr_pct": round(float(h_row.get("adr_pct", 5.0)), 1) if pd.notna(h_row.get("adr_pct")) else 5.0,
                "prev_day_gap_pct": round(float(h_row.get("prev_day_gap_pct", 0.0)), 1) if pd.notna(h_row.get("prev_day_gap_pct")) else 0.0,
                "prev_day_gap_up": bool(h_row.get("prev_day_gap_up", False)),
                "ml_50": round(float(h_row.get("ml_50", 0.0)), 3) if pd.notna(h_row.get("ml_50")) else None,
                "is_mechanical_volume_date": bool(h_row.get("is_mechanical_volume_date", False)),
                "calendar_anomaly": str(h_row.get("calendar_anomaly", "")) if pd.notna(h_row.get("calendar_anomaly")) else None,
                "rs_score": round(float(h_row.get("rs_score", 50.0)), 1) if pd.notna(h_row.get("rs_score")) else None,
                "stage2": bool(h_row.get("stage2", False)) if pd.notna(h_row.get("stage2")) else False,
                "dist_52w_high": round(float(h_row.get("dist_52w_high", -20.0)), 1) if pd.notna(h_row.get("dist_52w_high")) else None,
                "is_qualified": bool(len(disquals) == 0 and matches_filt),
                "matches_filters": bool(matches_filt),
                "disqualifications": disquals,
                "primary_reason": disquals[0] if disquals else None
            })

    def clean_json(obj):
        if isinstance(obj, dict):
            return {k: clean_json(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [clean_json(v) for v in obj]
        elif isinstance(obj, (np.floating, float)):
            return None if (pd.isna(obj) or np.isneginf(obj) or np.isposinf(obj)) else round(float(obj), 2)
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif pd.isna(obj):
            return None
        return obj

    t1_mode = request.args.get("t1_mode", "delayed")
    use_trade1 = request.args.get("use_trade1", "1") in ["1", "true", "True"]
    use_pyramid = request.args.get("use_pyramid", "1") in ["1", "true", "True"]
    use_ml_climax = request.args.get("use_ml_climax", "1") in ["1", "true", "True"]
    use_ml_stop = request.args.get("use_ml_stop", "1") in ["1", "true", "True"]
    use_multileg = request.args.get("use_multileg", "1") in ["1", "true", "True"]
    use_multileg_ml = request.args.get("use_multileg_ml", "1") in ["1", "true", "True"]
    try:
        climax_partial_pct = float(request.args.get("climax_partial_pct", "0.50"))
    except (ValueError, TypeError):
        climax_partial_pct = 0.50
    try:
        climax_r_hurdle = float(request.args.get("climax_r_hurdle", "3.0"))
    except (ValueError, TypeError):
        climax_r_hurdle = 3.0

    use_dyn = request.args.get("dynamic_trailer", "0") in ["1", "true", "True"]
    dossier = compute_dossier(sym, date_str, d, pos, ev_row_dict, t1_mode=t1_mode, use_pyramid=use_pyramid, use_ml_climax=use_ml_climax, use_ml_stop=use_ml_stop, use_multileg=use_multileg, use_multileg_ml=use_multileg_ml, use_trade1=use_trade1, ribbon_spans=(8, 12, 16, 21), use_dynamic_trailer=use_dyn, climax_partial_pct=climax_partial_pct, climax_r_hurdle=climax_r_hurdle)

    gap_val = round(float(ev_row_dict.get("gap_pct", 0.0) if ev_row_dict else ev_row_bar.get("gap_pct", 0.0)), 1)
    rvol_val = round(float(ev_row_dict.get("rvol", 0.0) if ev_row_dict else ev_row_bar.get("rvol", 0.0)), 1)
    ret_20d_val = round(float(ev_row_dict.get("ret_20d", 0.0)), 1) if (ev_row_dict and pd.notna(ev_row_dict.get("ret_20d"))) else 0.0
    ret_60d_val = round(float(ev_row_dict.get("ret_60d", 0.0)), 1) if (ev_row_dict and pd.notna(ev_row_dict.get("ret_60d"))) else 0.0
    max_gain_val = round(float(ev_row_dict.get("max_gain", 0.0)), 1) if (ev_row_dict and pd.notna(ev_row_dict.get("max_gain"))) else None
    subtype_val = str(ev_row_dict.get("subtype", "ep")) if ev_row_dict else "ep"

    rs_score_val = None
    stage2_val = False
    dist_52w_val = None
    if ev_row_dict and pd.notna(ev_row_dict.get("rs_score")):
        rs_score_val = float(ev_row_dict["rs_score"])
        stage2_val = bool(ev_row_dict.get("stage2", False))
        dist_52w_val = float(ev_row_dict["dist_52w_high"]) if pd.notna(ev_row_dict.get("dist_52w_high")) else None
    else:
        try:
            rs_file = Path(f"data/rs_history/rs_{date_str[:4]}.parquet")
            if rs_file.exists():
                rs_df = pd.read_parquet(
                    rs_file,
                    filters=[("symbol", "==", sym), ("date", "==", pd.Timestamp(date_str))],
                    columns=["rs_score", "stage2", "dist_52w_high"]
                )
                if not rs_df.empty:
                    rs_score_val = float(rs_df["rs_score"].iloc[0])
                    stage2_val = bool(rs_df["stage2"].iloc[0])
                    dist_52w_val = float(rs_df["dist_52w_high"].iloc[0])
        except Exception:
            pass
        if rs_score_val is None and pos >= 0 and len(d) > 0:
            try:
                c = float(d["close"].iloc[pos])
                h52 = float(d["high"].iloc[max(0, pos - 252):pos + 1].max()) if pos > 0 else c
                dist_52w_val = float((c / h52 - 1.0) * 100.0) if h52 > 0 else 0.0
                if "ema10" in d.columns and "ema20" in d.columns and "sma50" in d.columns and "sma200" in d.columns:
                    e10 = float(d["ema10"].iloc[pos])
                    e20 = float(d["ema20"].iloc[pos])
                    s50 = float(d["sma50"].iloc[pos])
                    s200 = float(d["sma200"].iloc[pos])
                    if pd.notna(e10) and pd.notna(e20) and pd.notna(s50) and pd.notna(s200):
                        stage2_val = bool(c >= e10 >= e20 >= s50 >= s200)
            except Exception:
                pass

    res = {
        "symbol": sym,
        "date": date_str,
        "subtype": subtype_val,
        "gap_pct": gap_val,
        "rvol": rvol_val,
        "ret_20d": ret_20d_val,
        "ret_60d": ret_60d_val,
        "max_gain": max_gain_val,
        "is_mechanical_volume_date": bool(ev_row_dict.get("is_mechanical_volume_date", False)) if ev_row_dict else False,
        "calendar_anomaly": str(ev_row_dict.get("calendar_anomaly", "")) if ev_row_dict and pd.notna(ev_row_dict.get("calendar_anomaly")) else None,
        "rs_score": rs_score_val,
        "stage2": stage2_val,
        "dist_52w_high": dist_52w_val,
        "forward_mfe_20d": dossier.get("ai_scores", {}).get("forward_mfe_20d"),
        "forward_mae_20d": dossier.get("ai_scores", {}).get("forward_mae_20d"),
        "prob_mfe_first": dossier.get("ai_scores", {}).get("prob_mfe_first"),
        "prob_barrier_2r": dossier.get("ai_scores", {}).get("prob_barrier_2r"),
        "bars": bars,
        "volume": volume,
        "vol_ma20": vol_ma20,
        "ema10": ema10,
        "ema20": ema20,
        "sma50": sma50,
        "larsson": larsson,
        "larsson_spans": list(larsson_spans),
        "event_index": pos,
        "level": level,
        "trigger": trigger,
        "dossier": dossier,
        "ticker_history": ticker_history,
        "all_ticker_events": all_ticker_events,
        "adr14": adr14_map,
        "exhaustion": compute_daily_exhaustion(d, pos, max_bars=120)
    }
    return jsonify(clean_json(res))

ANNOTATIONS_DIR = Path("data/annotations")
ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

@app.route("/api/annotations", methods=["GET", "POST"])
def api_annotations():
    if request.method == "GET":
        sym = request.args.get("symbol", "").upper().strip()
        if not sym:
            return jsonify({"symbol": "", "drawings": []})
        file_path = ANNOTATIONS_DIR / f"{sym}.json"
        if file_path.exists():
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return jsonify(data)
            except Exception as e:
                return jsonify({"symbol": sym, "drawings": [], "error": str(e)})
        return jsonify({"symbol": sym, "drawings": []})

    elif request.method == "POST":
        try:
            payload = request.get_json(force=True, silent=True) or {}
            sym = str(payload.get("symbol", "")).upper().strip()
            drawings = payload.get("drawings", [])
            if not sym:
                return jsonify({"success": False, "error": "Missing symbol"}), 400
            file_path = ANNOTATIONS_DIR / f"{sym}.json"
            if not drawings:
                if file_path.exists():
                    file_path.unlink()
            else:
                with open(file_path, "w", encoding="utf-8") as f:
                    json.dump({"symbol": sym, "drawings": drawings}, f, indent=2)
            return jsonify({"success": True, "count": len(drawings)})
        except Exception as e:
            return jsonify({"success": False, "error": str(e)}), 500

def main():
    parser = argparse.ArgumentParser(description="EP Review Server")
    parser.add_argument("--port", type=int, default=8782, help="Port to listen on (default: 8782)")
    args = parser.parse_args()

    get_df()
    print("=======================================================")
    print(f"🚀 EP Review Server running at: http://127.0.0.1:{args.port}")
    print("=======================================================")
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)

if __name__ == "__main__":
    main()
