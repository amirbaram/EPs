#!/usr/bin/env python3
"""serve_custom_scanner.py — Quantitative Trend, ATH & EMA Alignment Screener (Port 8793).

Institutional Screener and Studio workspace allowing real-time parameter tuning:
- % Distance from All-Time High (ATH)
- Minimum ATR ($ points) & ATR %
- Minimum 20-Day Dollar Volume ($M)
- Independent Price Above/Below EMA filters (EMA 9, 20, 50, 200)
- EMA Stacking configurations (Price > EMA20 > EMA50, Full Ribbon, Bearish Stacking)
- Interactive LightweightCharts candlestick engine with EMAs, ATH marker & Volume
- 1-Click TradingView export with exchange prefixes and plain-text file download.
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
from typing import Any, Dict, List, Optional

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

PORT = int(os.environ.get("PORT", 8793))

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

# In-memory cached dataframe of universe metrics
_SNAPSHOT_DF: Optional[pd.DataFrame] = None
_SNAPSHOT_LOCK = threading.Lock()


def get_cached_snapshot(force_refresh: bool = False) -> pd.DataFrame:
    global _SNAPSHOT_DF
    with _SNAPSHOT_LOCK:
        if _SNAPSHOT_DF is None or force_refresh:
            _SNAPSHOT_DF = cse.build_universe_snapshot(min_dollar_vol_floor=10.0, force_refresh=force_refresh)
        return _SNAPSHOT_DF


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Trend & Alignment Screener | EPs Studio</title>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root {
  --bg-dark: #0a0e17;
  --bg-card: #111827;
  --bg-card-subtle: #162032;
  --bg-hover: #1e293b;
  --border: #1f293d;
  --border-focus: #3b82f6;
  --text-main: #f1f5f9;
  --text-muted: #94a3b8;
  --text-dim: #64748b;
  --accent-blue: #3b82f6;
  --accent-cyan: #06b6d4;
  --accent-green: #10b981;
  --accent-amber: #f59e0b;
  --accent-red: #ef4444;
  --accent-purple: #a855f7;
  --accent-gold: #eab308;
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
  font-size: 13px;
}

/* Header */
header {
  height: 48px;
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 16px;
  flex-shrink: 0;
  gap: 12px;
}
.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 700;
  font-size: 15px;
  letter-spacing: -0.02em;
}
.brand .icon { color: var(--accent-blue); font-size: 18px; }
.badge-count {
  background: rgba(59, 130, 246, 0.15);
  color: var(--accent-blue);
  border: 1px solid rgba(59, 130, 246, 0.3);
  padding: 2px 8px;
  border-radius: 12px;
  font-family: 'JetBrains Mono', monospace;
  font-size: 11px;
  font-weight: 600;
}
.header-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}
.btn {
  background: var(--bg-card-subtle);
  border: 1px solid var(--border);
  color: var(--text-main);
  padding: 6px 12px;
  border-radius: 6px;
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  transition: all 0.15s ease;
}
.btn:hover { background: var(--bg-hover); border-color: var(--text-muted); }
.btn-primary {
  background: #2563eb;
  border-color: #3b82f6;
  color: #fff;
}
.btn-primary:hover { background: #1d4ed8; }

/* Filter Bar */
.filter-bar {
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  padding: 10px 16px;
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  align-items: center;
  flex-shrink: 0;
}
.filter-group {
  display: flex;
  align-items: center;
  gap: 6px;
}
.filter-label {
  color: var(--text-muted);
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  white-space: nowrap;
}
.form-input, .form-select {
  background: var(--bg-dark);
  border: 1px solid var(--border);
  color: var(--text-main);
  padding: 4px 8px;
  border-radius: 4px;
  font-size: 12px;
  font-family: 'JetBrains Mono', monospace;
  outline: none;
}
.form-input:focus, .form-select:focus {
  border-color: var(--accent-blue);
}
.form-input[type="number"] { width: 70px; }
.form-select { cursor: pointer; }

/* Main Split View */
.main-content {
  flex: 1;
  display: flex;
  overflow: hidden;
}

/* Left Table Panel */
.table-panel {
  width: 58%;
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  overflow: hidden;
  background: var(--bg-dark);
}
.table-scroll {
  flex: 1;
  overflow-y: auto;
  overflow-x: auto;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 12px;
  text-align: left;
}
th {
  background: var(--bg-card);
  color: var(--text-muted);
  padding: 8px 10px;
  font-weight: 600;
  position: sticky;
  top: 0;
  z-index: 10;
  border-bottom: 1px solid var(--border);
  cursor: pointer;
  user-select: none;
  white-space: nowrap;
}
th:hover { color: var(--text-main); }
th.sort-active { color: var(--accent-blue); }
td {
  padding: 6px 10px;
  border-bottom: 1px solid rgba(31, 41, 61, 0.6);
  white-space: nowrap;
  font-family: 'JetBrains Mono', monospace;
}
tr:hover { background: rgba(59, 130, 246, 0.06); cursor: pointer; }
tr.selected { background: rgba(59, 130, 246, 0.18) !important; }

.sym-col { font-weight: 700; color: #fff; display: flex; align-items: center; gap: 6px; }
.badge-exch {
  font-size: 9px;
  padding: 1px 4px;
  border-radius: 3px;
  background: var(--bg-card-subtle);
  color: var(--text-dim);
  font-family: 'Inter', sans-serif;
  font-weight: 600;
}
.pos-green { color: var(--accent-green); }
.neg-red { color: var(--accent-red); }
.ath-near { color: var(--accent-gold); font-weight: 700; }
.pill-stack {
  display: inline-block;
  font-size: 10px;
  padding: 2px 6px;
  border-radius: 4px;
  font-weight: 600;
  font-family: 'Inter', sans-serif;
}
.pill-stack-bull { background: rgba(16, 185, 129, 0.15); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.3); }
.pill-stack-super { background: rgba(6, 182, 212, 0.15); color: #22d3ee; border: 1px solid rgba(6, 182, 212, 0.3); }
.pill-stack-bear { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.3); }
.pill-neutral { background: rgba(100, 116, 139, 0.15); color: #94a3b8; border: 1px solid rgba(100, 116, 139, 0.2); }
.chk-lbl {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  cursor: pointer;
  font-size: 11px;
  color: var(--text-main);
  user-select: none;
  white-space: nowrap;
}
.coil-badge {
  display: inline-block;
  font-size: 10.5px;
  padding: 2px 6px;
  border-radius: 4px;
  font-weight: 700;
  font-family: 'JetBrains Mono', monospace;
}
.coil-aplus { background: rgba(234, 179, 8, 0.16); color: #fbbf24; border: 1px solid rgba(234, 179, 8, 0.4); }
.coil-coiling { background: rgba(6, 182, 212, 0.16); color: #22d3ee; border: 1px solid rgba(6, 182, 212, 0.35); }
.coil-tight { background: rgba(148, 163, 184, 0.14); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.25); }
.coil-loose { color: #64748b; }
.coil-pinned { background: rgba(100, 116, 139, 0.12); color: #64748b; border: 1px solid rgba(100, 116, 139, 0.2); }
.uc-hit { background: rgba(244, 63, 94, 0.16); color: #fb7185; border: 1px solid rgba(244, 63, 94, 0.4); }
.uc-muted { color: #94a3b8; }
.hud-coil-badge {
  font-size: 11px;
  padding: 2px 7px;
  border-radius: 4px;
  font-weight: 600;
  font-family: 'JetBrains Mono', monospace;
  background: rgba(17, 24, 39, 0.85);
  border: 1px solid var(--border);
  color: var(--text-muted);
}

/* Right Chart Panel */
.chart-panel {
  width: 42%;
  display: flex;
  flex-direction: column;
  background: var(--bg-dark);
  position: relative;
}
.chart-header {
  min-height: 48px;
  background: var(--bg-card);
  border-bottom: 1px solid var(--border);
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  padding: 6px 16px;
  gap: 8px;
  flex-shrink: 0;
}
.chart-title-box {
  display: flex;
  align-items: baseline;
  gap: 10px;
}
.chart-sym { font-size: 16px; font-weight: 700; font-family: 'JetBrains Mono', monospace; }
.chart-price { font-size: 14px; font-weight: 600; font-family: 'JetBrains Mono', monospace; }
.chart-hud {
  display: flex;
  gap: 12px;
  font-size: 11px;
  font-family: 'JetBrains Mono', monospace;
}
.hud-item { display: flex; align-items: center; gap: 4px; }
.dot { width: 8px; height: 8px; border-radius: 50%; }
.dot-ema9 { background: #38bdf8; }
.dot-ema20 { background: #fbbf24; }
.dot-ema50 { background: #34d399; }
.dot-ema200 { background: #c084fc; }
.dot-ath { background: #eab308; }

#tv-chart-container {
  flex: 1;
  width: 100%;
  height: 100%;
  position: relative;
}

/* Loading / Empty States */
.loading-overlay {
  position: absolute;
  inset: 0;
  background: rgba(10, 14, 23, 0.7);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 14px;
  font-weight: 500;
  color: var(--text-muted);
  z-index: 50;
  pointer-events: none;
  opacity: 0;
  transition: opacity 0.2s ease;
}
.loading-overlay.active { opacity: 1; pointer-events: auto; }
</style>
</head>
<body>

<header>
  <div class="brand">
    <span class="icon">⚡</span>
    <span>Trend & Alignment Screener</span>
    <span class="badge-count" id="count-badge">0 Stocks</span>
  </div>
  <div class="header-actions">
    <button class="btn" onclick="copyTradingViewList()" title="Copy comma-separated list of symbols for TradingView">
      📋 Copy for TV
    </button>
    <button class="btn" onclick="downloadWatchlistTxt()" title="Download watchlist grouped by Theme into TradingView section dividers">
      ⬇ Download by Theme .txt
    </button>
    <button class="btn" onclick="triggerRefreshCache()" title="Refresh database bars snapshot">
      🔄 Refresh Cache
    </button>
  </div>
</header>

<div class="filter-bar">
  <!-- Presets -->
  <div class="filter-group">
    <span class="filter-label">Preset:</span>
    <select class="form-select" id="sel-preset" onchange="applyPreset(this.value)">
      <option value="custom">-- Custom Setup --</option>
      <option value="ath_leaders" selected>ATH Leaders (≤ 5% ATH, Bullish Stack, >$100M)</option>
      <option value="super_ribbon">Super Ribbon (Price > 9 > 20 > 50 > 200)</option>
      <option value="high_vol_breakout">High Vol Breakout (≤ 10% ATH, ATR% ≥ 3.5%)</option>
      <option value="stage4_short">Stage 4 Breakdown (Price < 20 < 50, >15% below ATH)</option>
    </select>
  </div>

  <!-- High Benchmark -->
  <div class="filter-group">
    <span class="filter-label">High Benchmark:</span>
    <select class="form-select" id="sel-benchmark" onchange="runScan()">
      <option value="52w" selected>52-Week High (1Y)</option>
      <option value="2y">2-Year High</option>
      <option value="ath">All-Time High (ATH)</option>
    </select>
  </div>

  <!-- Distance from Selected High -->
  <div class="filter-group">
    <span class="filter-label">Max % from High:</span>
    <input type="number" id="inp-max-ath" class="form-input" value="5.0" step="0.5" min="0" max="100" onchange="runScan()"/>
    <span style="color:var(--text-dim)">%</span>
  </div>

  <div class="filter-group">
    <span class="filter-label">Min % from High:</span>
    <input type="number" id="inp-min-ath" class="form-input" value="0.0" step="0.5" min="0" max="100" onchange="runScan()"/>
    <span style="color:var(--text-dim)">%</span>
  </div>

  <!-- Volatility -->
  <div class="filter-group">
    <span class="filter-label">Min ATR%:</span>
    <input type="number" id="inp-min-atrpct" class="form-input" value="2.0" step="0.5" min="0" onchange="runScan()"/>
    <span style="color:var(--text-dim)">%</span>
  </div>

  <!-- Liquidity -->
  <div class="filter-group">
    <span class="filter-label">Min $Vol (20D):</span>
    <input type="number" id="inp-min-dvol" class="form-input" value="100" step="10" min="0" onchange="runScan()"/>
    <span style="color:var(--text-dim)">$M</span>
  </div>

  <!-- Price Floor -->
  <div class="filter-group">
    <span class="filter-label">Min Price:</span>
    <input type="number" id="inp-min-price" class="form-input" value="10.0" step="1" min="1" onchange="runScan()"/>
  </div>

  <!-- Stacking of EMAs -->
  <div class="filter-group">
    <span class="filter-label">EMA Stacking:</span>
    <select class="form-select" id="sel-stack" onchange="runScan()">
      <option value="any">Any / Off</option>
      <option value="bull_20_50" selected>Bullish (Price > 20 > 50)</option>
      <option value="bull_full">Super Ribbon (Price > 9 > 20 > 50 > 200)</option>
      <option value="bear_20_50">Bearish (Price < 20 < 50)</option>
      <option value="bear_full">Super Bearish (Price < 9 < 20 < 50 < 200)</option>
    </select>
  </div>

  <!-- Price vs Specific EMAs -->
  <div class="filter-group">
    <span class="filter-label">vs EMA 20:</span>
    <select class="form-select" id="sel-ema20" onchange="runScan()">
      <option value="any">Any</option>
      <option value="above">Above</option>
      <option value="below">Below</option>
    </select>
  </div>

  <div class="filter-group">
    <span class="filter-label">vs EMA 50:</span>
    <select class="form-select" id="sel-ema50" onchange="runScan()">
      <option value="any">Any</option>
      <option value="above">Above</option>
      <option value="below">Below</option>
    </select>
  </div>

  <div class="filter-group">
    <span class="filter-label">Sector:</span>
    <select class="form-select" id="sel-sector" onchange="runScan()">
      <option value="all">All Sectors</option>
      <option value="Technology">Technology</option>
      <option value="Healthcare">Healthcare</option>
      <option value="Financial Services">Financial Services</option>
      <option value="Consumer Cyclical">Consumer Cyclical</option>
      <option value="Industrials">Industrials</option>
      <option value="Communication Services">Communication</option>
      <option value="Energy">Energy</option>
      <option value="Basic Materials">Basic Materials</option>
      <option value="Utilities">Utilities</option>
      <option value="Real Estate">Real Estate</option>
    </select>
  </div>

  <!-- Contraction Filters -->
  <div class="filter-group">
    <span class="filter-label">Min Coil:</span>
    <input type="number" id="inp-min-coil" class="form-input" style="width:58px;" min="0" max="100" step="5" placeholder="0" onchange="runScan()"/>
  </div>

  <div class="filter-group">
    <span class="filter-label">Coil Tier:</span>
    <select class="form-select" id="sel-coil-tier" onchange="runScan()">
      <option value="any" selected>All Tiers</option>
      <option value="coil_a_plus">Coil A+ (≥80)</option>
      <option value="coiling_plus">Coiling (≥65)</option>
      <option value="tightening_plus">Tightening (≥50)</option>
      <option value="exclude_pinned">Exclude Pinned</option>
    </select>
  </div>

  <div class="filter-group">
    <label class="chk-lbl" title="Show only symbols currently inside TTM BB/KC Squeeze">
      <input type="checkbox" id="chk-in-squeeze" onchange="runScan()"/>
      <span>TTM Sqz</span>
    </label>
  </div>

  <!-- Daily SwingPivots Undercut Low Filter -->
  <div class="filter-group">
    <label class="chk-lbl" title="First undercut of recent confirmed SwingPivots daily low. Positive = below pivot low; 0 = touches/breaches; negative = approaching from above. Resets only on a new confirmed pivot low.">
      <input type="checkbox" id="chk-undercut-low" onchange="runScan()"/>
      <span>Undercut Low</span>
    </label>
  </div>

  <div class="filter-group">
    <span class="filter-label" title="ATR-fraction threshold: >0 below pivot low, 0 exact touch, <0 approaching from above">UC Thr (ATR):</span>
    <input type="number" id="inp-undercut-thr" class="form-input" style="width:64px;" value="0.0" step="0.05" onchange="runScan()"/>
  </div>
</div>

<div class="main-content">
  <!-- Left Table -->
  <div class="table-panel">
    <div class="table-scroll">
      <table>
        <thead>
          <tr>
            <th onclick="changeSort('symbol')">Symbol</th>
            <th onclick="changeSort('close')">Price</th>
            <th onclick="changeSort('pct_change')">1D %</th>
            <th onclick="changeSort('dist_pct')" class="sort-active" id="th-dist-ath">% from 52W High ▾</th>
            <th onclick="changeSort('atr_pct')">ATR %</th>
            <th onclick="changeSort('contraction_score')" title="Long-Horizon Contraction Score (0-100)">Coil</th>
            <th onclick="changeSort('accum_score')" title="Institutional Accumulation Score (0-100)">Accum</th>
            <th onclick="changeSort('uc_cur_depth_atr')" title="Current bar undercut depth vs recent confirmed SwingPivots low (in ATRs)">UC Low</th>
            <th onclick="changeSort('dollar_vol_m')">$Vol (20D)</th>
            <th>Alignment / Stacking</th>
            <th onclick="changeSort('sector')">Sector</th>
            <th>Theme</th>
          </tr>
        </thead>
        <tbody id="table-body">
          <!-- Rendered via JS -->
        </tbody>
      </table>
    </div>
  </div>

  <!-- Right Chart -->
  <div class="chart-panel">
    <div class="chart-header">
      <div class="chart-title-box">
        <span class="chart-sym" id="chart-sym">--</span>
        <span class="chart-price" id="chart-price">--</span>
        <span class="hud-coil-badge" id="hud-coil-badge">--</span>
      </div>
      <div class="chart-hud">
        <div class="hud-item"><span class="dot dot-ema9"></span><span>9 EMA</span></div>
        <div class="hud-item"><span class="dot dot-ema20"></span><span>20 EMA</span></div>
        <div class="hud-item"><span class="dot dot-ema50"></span><span>50 EMA</span></div>
        <div class="hud-item"><span class="dot dot-ema200"></span><span>200 EMA</span></div>
        <div class="hud-item"><span class="dot dot-ath"></span><span>ATH Line</span></div>
        <label class="chk-lbl" title="Overlay BB(20,2σ) cyan dashed & KC(20,1.5 ATR20) orange dotted">
          <input type="checkbox" id="chk-ov-sqz" onchange="toggleContractionOverlays()"/>
          <span>BB/KC Squeeze</span>
        </label>
        <label class="chk-lbl" title="Overlay causal 35-bar TrendLab OLS envelope">
          <input type="checkbox" id="chk-ov-ols" onchange="toggleContractionOverlays()"/>
          <span>OLS Envelope</span>
        </label>
      </div>
    </div>
    <div id="tv-chart-container"></div>
    <div class="loading-overlay" id="loading-overlay">Loading Chart...</div>
  </div>
</div>

<script>
let currentResults = [];
let selectedSymbol = null;
let currentSort = 'dist_ath_pct';
let currentAsc = true;
let chart = null;
let candleSeries = null;
let volumeSeries = null;
let ema9Series = null;
let ema20Series = null;
let ema50Series = null;
let ema200Series = null;
let bbUpperSeries = null;
let bbLowerSeries = null;
let kcUpperSeries = null;
let kcLowerSeries = null;
let olsUpperSeries = null;
let olsLowerSeries = null;
let athLine = null;
let pivotLowLine = null;
let lastChartUndercut = null;
let hasInitialChartLoaded = false;
let prevBarCount = 0;
let chartLoadSeq = 0;
const MIN_RIGHT_OFFSET_BARS = 14;

// Initialize LightweightCharts
function initChart() {
  const container = document.getElementById('tv-chart-container');
  chart = LightweightCharts.createChart(container, {
    layout: {
      background: { color: '#0a0e17' },
      textColor: '#94a3b8',
      fontSize: 11,
      fontFamily: "'JetBrains Mono', monospace"
    },
    grid: {
      vertLines: { color: 'rgba(31, 41, 61, 0.4)' },
      horzLines: { color: 'rgba(31, 41, 61, 0.4)' }
    },
    crosshair: {
      mode: LightweightCharts.CrosshairMode.Normal,
    },
    rightPriceScale: {
      borderColor: '#1f293d',
      autoScale: true,
      scaleMargins: { top: 0.08, bottom: 0.22 }
    },
    timeScale: {
      borderColor: '#1f293d',
      timeVisible: true,
      secondsVisible: false,
      rightOffset: MIN_RIGHT_OFFSET_BARS
    }
  });

  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981',
    downColor: '#ef4444',
    borderVisible: false,
    wickUpColor: '#10b981',
    wickDownColor: '#ef4444'
  });

  volumeSeries = chart.addHistogramSeries({
    color: '#26a69a',
    priceFormat: { type: 'volume' },
    priceScaleId: 'volume'
  });
  volumeSeries.priceScale().applyOptions({
    autoScale: true,
    scaleMargins: { top: 0.82, bottom: 0 }
  });

  ema9Series = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1.5, title: '9 EMA' });
  ema20Series = chart.addLineSeries({ color: '#fbbf24', lineWidth: 1.5, title: '20 EMA' });
  ema50Series = chart.addLineSeries({ color: '#34d399', lineWidth: 2, title: '50 EMA' });
  ema200Series = chart.addLineSeries({ color: '#c084fc', lineWidth: 2, title: '200 EMA' });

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

  window.addEventListener('resize', () => {
    chart.resize(container.clientWidth, container.clientHeight);
  });
}

function toggleContractionOverlays() {
  if (!chart) return;
  const showSqz = Boolean(document.getElementById('chk-ov-sqz')?.checked);
  const showOls = Boolean(document.getElementById('chk-ov-ols')?.checked);
  if (bbUpperSeries) bbUpperSeries.applyOptions({ visible: showSqz });
  if (bbLowerSeries) bbLowerSeries.applyOptions({ visible: showSqz });
  if (kcUpperSeries) kcUpperSeries.applyOptions({ visible: showSqz });
  if (kcLowerSeries) kcLowerSeries.applyOptions({ visible: showSqz });
  if (olsUpperSeries) olsUpperSeries.applyOptions({ visible: showOls });
  if (olsLowerSeries) olsLowerSeries.applyOptions({ visible: showOls });
}

async function loadChartData(sym) {
  if (!sym) return;
  const seq = ++chartLoadSeq;
  document.getElementById('loading-overlay').classList.add('active');
  try {
    const res = await fetch(`/api/chart/${sym}`);
    const data = await res.json();
    if (seq !== chartLoadSeq) return;
    if (!data || !data.candles || data.candles.length === 0) return;

    // Preserve user's X-axis pan/zoom when switching tickers (using logical range so right padding is kept)
    const savedLogicalRange = hasInitialChartLoaded ? chart.timeScale().getVisibleLogicalRange() : null;
    const oldBarCount = prevBarCount;

    candleSeries.setData(data.candles);
    volumeSeries.setData(data.volumes);
    ema9Series.setData(data.ema9);
    ema20Series.setData(data.ema20);
    ema50Series.setData(data.ema50);
    ema200Series.setData(data.ema200);

    const ov = data.overlays || {};
    if (bbUpperSeries) bbUpperSeries.setData(ov.bb_upper || []);
    if (bbLowerSeries) bbLowerSeries.setData(ov.bb_lower || []);
    if (kcUpperSeries) kcUpperSeries.setData(ov.kc_upper || []);
    if (kcLowerSeries) kcLowerSeries.setData(ov.kc_lower || []);
    if (olsUpperSeries) olsUpperSeries.setData(ov.ols_upper || []);
    if (olsLowerSeries) olsLowerSeries.setData(ov.ols_lower || []);
    toggleContractionOverlays();

    // Benchmark price line
    if (athLine) {
      candleSeries.removePriceLine(athLine);
      athLine = null;
    }
    const bench = document.getElementById('sel-benchmark')?.value || '52w';
    let targetPrice = data.high_52w;
    let targetTitle = `52W High $${(data.high_52w || 0).toFixed(2)}`;
    if (bench === '2y') {
      targetPrice = data.high_2y || data.high_52w;
      targetTitle = `2Y High $${(targetPrice || 0).toFixed(2)}`;
    } else if (bench === 'ath') {
      targetPrice = data.ath;
      targetTitle = `ATH $${(data.ath || 0).toFixed(2)}`;
    }

    if (targetPrice > 0) {
      athLine = candleSeries.createPriceLine({
        price: targetPrice,
        color: '#eab308',
        lineWidth: 1.5,
        lineStyle: LightweightCharts.LineStyle.Dashed,
        axisLabelVisible: true,
        title: targetTitle
      });
    }

    lastChartUndercut = data.undercut || null;
    updatePivotLowLine();

    // Always auto-fit Y-axis to the newly loaded ticker and keep volume compact at bottom
    chart.priceScale('right').applyOptions({
      autoScale: true,
      scaleMargins: { top: 0.08, bottom: 0.22 }
    });
    volumeSeries.priceScale().applyOptions({
      autoScale: true,
      scaleMargins: { top: 0.82, bottom: 0 }
    });

    document.getElementById('chart-sym').textContent = `${data.exchange}:${sym}`;
    document.getElementById('chart-price').textContent = `$${data.last_close.toFixed(2)} (${data.pct_change > 0 ? '+' : ''}${data.pct_change.toFixed(2)}%)`;

    const coilBadgeEl = document.getElementById('hud-coil-badge');
    if (coilBadgeEl) {
      const co = data.contraction || {};
      if (co.contraction_tier === 'Pinned') {
        coilBadgeEl.textContent = 'Pinned';
        coilBadgeEl.style.color = '#64748b';
      } else if (co.contraction_score != null) {
        const sqzStr = co.squeeze_bars > 0 ? ` · Sqz ${co.squeeze_bars}b` : '';
        const accStr = co.accum_score != null ? ` · Acc ${Math.round(co.accum_score)}` : '';
        coilBadgeEl.textContent = `Coil ${Math.round(co.contraction_score)} (${co.contraction_tier})${sqzStr}${accStr}`;
        coilBadgeEl.style.color = co.contraction_score >= 80 ? '#fbbf24' : (co.contraction_score >= 65 ? '#22d3ee' : '#cbd5e1');
      } else {
        coilBadgeEl.textContent = '--';
        coilBadgeEl.style.color = '#94a3b8';
      }
    }

    const n = data.candles.length;
    prevBarCount = n;

    if (!hasInitialChartLoaded || !savedLogicalRange) {
      chart.timeScale().setVisibleLogicalRange({
        from: 0,
        to: n - 1 + MIN_RIGHT_OFFSET_BARS
      });
      hasInitialChartLoaded = true;
    } else {
      const span = Math.max(15, savedLogicalRange.to - savedLogicalRange.from);
      const refLast = oldBarCount > 0 ? (oldBarCount - 1) : (n - 1);
      let rightMargin = savedLogicalRange.to - refLast;
      // If viewing the current/latest bar, keep enough right margin so Y-axis labels don't overlap candles
      if (rightMargin >= -2) {
        rightMargin = Math.max(rightMargin, MIN_RIGHT_OFFSET_BARS);
      }
      const newTo = (n - 1) + rightMargin;
      const newFrom = newTo - span;
      chart.timeScale().setVisibleLogicalRange({ from: newFrom, to: newTo });
    }
  } catch (err) {
    console.error('Failed to load chart:', err);
  } finally {
    if (seq === chartLoadSeq) {
      document.getElementById('loading-overlay').classList.remove('active');
    }
  }
}

// Preset application
function applyPreset(val) {
  if (val === 'ath_leaders') {
    document.getElementById('inp-max-ath').value = 5.0;
    document.getElementById('inp-min-ath').value = 0.0;
    document.getElementById('inp-min-atrpct').value = 2.0;
    document.getElementById('inp-min-dvol').value = 100;
    document.getElementById('sel-stack').value = 'bull_20_50';
    document.getElementById('sel-ema20').value = 'any';
    document.getElementById('sel-ema50').value = 'any';
  } else if (val === 'super_ribbon') {
    document.getElementById('inp-max-ath').value = 15.0;
    document.getElementById('inp-min-ath').value = 0.0;
    document.getElementById('inp-min-atrpct').value = 2.0;
    document.getElementById('inp-min-dvol').value = 100;
    document.getElementById('sel-stack').value = 'bull_full';
    document.getElementById('sel-ema20').value = 'any';
    document.getElementById('sel-ema50').value = 'any';
  } else if (val === 'high_vol_breakout') {
    document.getElementById('inp-max-ath').value = 10.0;
    document.getElementById('inp-min-ath').value = 0.0;
    document.getElementById('inp-min-atrpct').value = 3.5;
    document.getElementById('inp-min-dvol').value = 100;
    document.getElementById('sel-stack').value = 'any';
    document.getElementById('sel-ema20').value = 'above';
    document.getElementById('sel-ema50').value = 'above';
  } else if (val === 'stage4_short') {
    document.getElementById('inp-max-ath').value = 100.0;
    document.getElementById('inp-min-ath').value = 15.0;
    document.getElementById('inp-min-atrpct').value = 2.0;
    document.getElementById('inp-min-dvol').value = 100;
    document.getElementById('sel-stack').value = 'bear_20_50';
    document.getElementById('sel-ema20').value = 'below';
    document.getElementById('sel-ema50').value = 'below';
  }
  runScan();
}

function updatePivotLowLine() {
  if (!candleSeries) return;
  if (pivotLowLine) {
    candleSeries.removePriceLine(pivotLowLine);
    pivotLowLine = null;
  }
  const ucOn = Boolean(document.getElementById('chk-undercut-low')?.checked);
  if (ucOn && lastChartUndercut && lastChartUndercut.uc_has_pivot_low && lastChartUndercut.uc_pivot_low_price > 0) {
    const pPrice = Number(lastChartUndercut.uc_pivot_low_price);
    const pDate = lastChartUndercut.uc_pivot_low_date || '';
    pivotLowLine = candleSeries.createPriceLine({
      price: pPrice,
      color: '#f43f5e',
      lineWidth: 1.5,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: `Pivot Low $${pPrice.toFixed(2)}${pDate ? ' (' + pDate + ')' : ''}`
    });
  }
}

async function runScan() {
  const bench = document.getElementById('sel-benchmark')?.value || '52w';
  const benchLabel = bench === '52w' ? '52W High' : (bench === '2y' ? '2Y High' : 'ATH');
  const thEl = document.getElementById('th-dist-ath');
  if (thEl) thEl.textContent = `% from ${benchLabel} ▾`;

  const p = new URLSearchParams({
    high_benchmark: bench,
    max_dist_ath_pct: document.getElementById('inp-max-ath').value,
    min_dist_ath_pct: document.getElementById('inp-min-ath').value,
    min_atr_pct: document.getElementById('inp-min-atrpct').value,
    min_dollar_vol_m: document.getElementById('inp-min-dvol').value,
    min_price: document.getElementById('inp-min-price').value,
    ema_stacking: document.getElementById('sel-stack').value,
    ema20_pos: document.getElementById('sel-ema20').value,
    ema50_pos: document.getElementById('sel-ema50').value,
    sector: document.getElementById('sel-sector').value,
    min_contraction_score: document.getElementById('inp-min-coil').value,
    contraction_tier: document.getElementById('sel-coil-tier').value,
    in_squeeze_only: document.getElementById('chk-in-squeeze').checked ? 'true' : 'false',
    undercut_low_only: document.getElementById('chk-undercut-low').checked ? 'true' : 'false',
    undercut_threshold_atr: document.getElementById('inp-undercut-thr').value || '0.0',
    sort_by: currentSort,
    ascending: currentAsc ? 'true' : 'false'
  });

  const res = await fetch(`/api/scan?${p.toString()}`);
  const data = await res.json();
  currentResults = data.results || [];
  renderTable();

  // If first run and we have results, select top symbol
  if (currentResults.length > 0 && (!selectedSymbol || !currentResults.some(r => r.symbol === selectedSymbol))) {
    selectRow(currentResults[0].symbol);
  } else {
    updatePivotLowLine();
  }
}

function renderTable() {
  document.getElementById('count-badge').textContent = `${currentResults.length} Stocks`;
  const tbody = document.getElementById('table-body');
  tbody.innerHTML = '';

  currentResults.forEach(r => {
    const tr = document.createElement('tr');
    if (r.symbol === selectedSymbol) tr.classList.add('selected');
    tr.onclick = () => selectRow(r.symbol);

    let stackPill = '<span class="pill-stack pill-neutral">--</span>';
    if (r.stack_bull_full) {
      stackPill = '<span class="pill-stack pill-stack-super">Ribbon (9>20>50>200)</span>';
    } else if (r.stack_bull_20_50) {
      stackPill = '<span class="pill-stack pill-stack-bull">Bullish (20>50)</span>';
    } else if (r.stack_bear_full) {
      stackPill = '<span class="pill-stack pill-stack-bear">Bear Ribbon</span>';
    } else if (r.stack_bear_20_50) {
      stackPill = '<span class="pill-stack pill-stack-bear">Bearish (<20<50)</span>';
    }

    const pctClass = r.pct_change >= 0 ? 'pos-green' : 'neg-red';
    const distVal = (r.dist_pct !== undefined ? r.dist_pct : r.dist_ath_pct) || 0.0;
    const athNearClass = distVal <= 3.0 ? 'ath-near' : '';
    const highVal = (r.benchmark_high !== undefined ? r.benchmark_high : r.ath) || 0.0;

    let coilCell = '<span class="coil-loose">--</span>';
    if (r.contraction_tier === 'Pinned') {
      coilCell = '<span class="coil-badge coil-pinned" title="Buyout cash-pin vetoed">Pinned</span>';
    } else if (r.contraction_score != null) {
      const sc = Math.round(Number(r.contraction_score));
      const sqz = (r.squeeze_bars && r.squeeze_bars > 0) ? ` · ${r.squeeze_bars}b` : '';
      const cls = sc >= 80 ? 'coil-badge coil-aplus' : (sc >= 65 ? 'coil-badge coil-coiling' : (sc >= 50 ? 'coil-badge coil-tight' : 'coil-loose'));
      const tip = `${r.contraction_tier || ''} | BBW ${r.bbw_pct_125 != null ? r.bbw_pct_125 + '%' : '--'} | VPR ${r.vpr_252 != null ? r.vpr_252 + '%' : '--'}`;
      coilCell = `<span class="${cls}" title="${tip}">${sc}${sqz}</span>`;
    }
    const accVal = r.accum_score != null ? Math.round(Number(r.accum_score)) : null;
    const accCell = accVal != null ? `<span style="color:${accVal >= 65 ? 'var(--accent-green)' : 'var(--text-muted)'}; font-weight:${accVal >= 65 ? 700 : 400};">${accVal}</span>` : '<span class="coil-loose">--</span>';

    let ucCell = '<span class="coil-loose">--</span>';
    if (r.uc_has_pivot_low && r.uc_cur_depth_atr != null) {
      const depth = Number(r.uc_cur_depth_atr);
      const sign = depth > 0 ? '+' : '';
      const pPrice = r.uc_pivot_low_price != null ? `$${Number(r.uc_pivot_low_price).toFixed(2)}` : '--';
      const tip = `Pivot Low ${pPrice} (${r.uc_pivot_low_date || '--'}, ${r.uc_pivot_low_tag || '--'})`;
      if (r.uc_is_undercut) {
        ucCell = `<span class="coil-badge uc-hit" title="${tip}">${sign}${depth.toFixed(2)} ATR</span>`;
      } else {
        ucCell = `<span class="uc-muted" title="${tip}">${sign}${depth.toFixed(2)}</span>`;
      }
    }

    tr.innerHTML = `
      <td>
        <div class="sym-col">
          <span>${r.symbol}</span>
          <span class="badge-exch">${r.exchange}</span>
        </div>
      </td>
      <td>$${r.close.toFixed(2)}</td>
      <td class="${pctClass}">${r.pct_change > 0 ? '+' : ''}${r.pct_change.toFixed(2)}%</td>
      <td class="${athNearClass}" title="${r.benchmark_label || 'High'}: $${highVal.toFixed(2)}">${distVal.toFixed(2)}%</td>
      <td>${r.atr_pct.toFixed(2)}%</td>
      <td>${coilCell}</td>
      <td>${accCell}</td>
      <td>${ucCell}</td>
      <td>$${r.dollar_vol_m.toFixed(1)}M</td>
      <td>${stackPill}</td>
      <td style="color:var(--text-muted); font-family:'Inter', sans-serif;">${r.sector}</td>
      <td style="color:var(--text-dim); font-family:'Inter', sans-serif;">${r.theme}</td>
    `;
    tbody.appendChild(tr);
  });
}

function selectRow(sym, shouldScroll = false) {
  selectedSymbol = sym;
  document.querySelectorAll('tbody tr').forEach(tr => tr.classList.remove('selected'));
  const rows = document.querySelectorAll('tbody tr');
  const idx = currentResults.findIndex(r => r.symbol === sym);
  if (idx >= 0 && rows[idx]) {
    rows[idx].classList.add('selected');
    if (shouldScroll) {
      rows[idx].scrollIntoView({ block: 'nearest' });
    }
  }
  loadChartData(sym);
}

// Keyboard navigation: ArrowDown/ArrowUp, j/k, Space, Home/End
document.addEventListener('keydown', (e) => {
  const tag = (document.activeElement && document.activeElement.tagName) || '';
  if (['INPUT', 'SELECT', 'TEXTAREA'].includes(tag)) return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (!currentResults || currentResults.length === 0) return;

  const curIdx = currentResults.findIndex(r => r.symbol === selectedSymbol);
  let nextIdx = null;
  if (e.key === 'ArrowDown' || e.key === 'j' || e.key === ' ') {
    nextIdx = curIdx < 0 ? 0 : Math.min(curIdx + 1, currentResults.length - 1);
  } else if (e.key === 'ArrowUp' || e.key === 'k') {
    nextIdx = curIdx < 0 ? 0 : Math.max(curIdx - 1, 0);
  } else if (e.key === 'Home') {
    nextIdx = 0;
  } else if (e.key === 'End') {
    nextIdx = currentResults.length - 1;
  }

  if (nextIdx !== null && nextIdx !== curIdx) {
    e.preventDefault();
    selectRow(currentResults[nextIdx].symbol, true);
  } else if (nextIdx !== null) {
    e.preventDefault();
  }
});

function changeSort(col) {
  if (currentSort === col) {
    currentAsc = !currentAsc;
  } else {
    currentSort = col;
    currentAsc = (col === 'dist_ath_pct' || col === 'symbol');
  }
  runScan();
}

function copyTradingViewList() {
  if (currentResults.length === 0) {
    alert("No symbols in scan result to copy.");
    return;
  }
  const tvStrings = currentResults.map(r => r.full_symbol).join(', ');
  navigator.clipboard.writeText(tvStrings).then(() => {
    alert(`Copied ${currentResults.length} symbols to clipboard formatted for TradingView!`);
  });
}

function downloadWatchlistTxt() {
  if (currentResults.length === 0) {
    alert("No symbols in scan result to download.");
    return;
  }
  const groups = {};
  currentResults.forEach(r => {
    let th = (r.theme && r.theme !== "--" && r.theme.trim()) ? r.theme.split(',')[0].trim() : (r.sector && r.sector !== 'Unassigned' ? r.sector : "General / Other");
    if (!groups[th]) groups[th] = [];
    groups[th].push(r.full_symbol);
  });
  const sortedThemes = Object.keys(groups).sort((a, b) => {
    const aGen = a.startsWith("General") || a.startsWith("Unassigned");
    const bGen = b.startsWith("General") || b.startsWith("Unassigned");
    if (aGen && !bGen) return 1;
    if (!aGen && bGen) return -1;
    return groups[b].length - groups[a].length;
  });
  const lines = [];
  const bench = document.getElementById('sel-benchmark')?.value || '52w';
  const benchLabel = bench === '52w' ? '52W High' : (bench === '2y' ? '2Y High' : 'ATH');
  lines.push(`### Trend Screener (${benchLabel} - ${new Date().toISOString().slice(0, 10)})`);
  sortedThemes.forEach(th => {
    lines.push(`### ${th}`);
    groups[th].forEach(sym => lines.push(sym));
  });
  const content = lines.join('\n');
  const blob = new Blob([content], { type: 'text/plain' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `screener_by_theme_${new Date().toISOString().slice(0, 10)}.txt`;
  a.click();
}

async function triggerRefreshCache() {
  if (!confirm("Re-scan full universe from latest daily bars? This takes about 5 seconds.")) return;
  document.getElementById('loading-overlay').classList.add('active');
  try {
    const res = await fetch('/api/refresh', { method: 'POST' });
    const data = await res.json();
    alert(`Snapshot refreshed! Evaluated ${data.total_symbols} liquid symbols.`);
    runScan();
  } catch (err) {
    alert("Error refreshing snapshot: " + err);
  } finally {
    document.getElementById('loading-overlay').classList.remove('active');
  }
}

window.addEventListener('DOMContentLoaded', () => {
  runScan();
  try {
    initChart();
  } catch (err) {
    console.error("Chart init error:", err);
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/scan")
def api_scan():
    """Execute real-time filter query on universe snapshot."""
    df = get_cached_snapshot()

    high_benchmark = request.args.get("high_benchmark", default="52w")
    max_dist_ath = request.args.get("max_dist_ath_pct", type=float)
    min_dist_ath = request.args.get("min_dist_ath_pct", type=float)
    min_atr = request.args.get("min_atr", type=float)
    min_atr_pct = request.args.get("min_atr_pct", type=float)
    min_dvol = request.args.get("min_dollar_vol_m", type=float)
    min_price = request.args.get("min_price", type=float)
    max_price = request.args.get("max_price", type=float)
    ema9_pos = request.args.get("ema9_pos", default="any")
    ema20_pos = request.args.get("ema20_pos", default="any")
    ema50_pos = request.args.get("ema50_pos", default="any")
    ema200_pos = request.args.get("ema200_pos", default="any")
    ema_stacking = request.args.get("ema_stacking", default="any")
    sector = request.args.get("sector", default="all")
    min_contraction_score = request.args.get("min_contraction_score", type=float)
    contraction_tier = request.args.get("contraction_tier", default="any")
    in_squeeze_only = request.args.get("in_squeeze_only", default="false").lower() == "true"
    undercut_low_only = request.args.get("undercut_low_only", default="false").lower() == "true"
    uc_thr_raw = request.args.get("undercut_threshold_atr", type=float)
    undercut_threshold_atr = 0.0 if uc_thr_raw is None else uc_thr_raw
    sort_by = request.args.get("sort_by", default="dist_pct")
    ascending = request.args.get("ascending", default="true").lower() == "true"

    results = cse.filter_snapshot(
        df=df,
        high_benchmark=high_benchmark,
        max_dist_ath_pct=max_dist_ath,
        min_dist_ath_pct=min_dist_ath,
        min_atr=min_atr,
        min_atr_pct=min_atr_pct,
        min_dollar_vol_m=min_dvol,
        min_price=min_price,
        max_price=max_price,
        ema9_pos=ema9_pos,
        ema20_pos=ema20_pos,
        ema50_pos=ema50_pos,
        ema200_pos=ema200_pos,
        ema_stacking=ema_stacking,
        sector=sector,
        min_contraction_score=min_contraction_score,
        contraction_tier=contraction_tier,
        in_squeeze_only=in_squeeze_only,
        undercut_low_only=undercut_low_only,
        undercut_threshold_atr=undercut_threshold_atr,
        sort_by=sort_by,
        ascending=ascending,
        limit=500,
    )

    return jsonify({"count": len(results), "results": results})


@app.route("/api/chart/<symbol>")
def api_chart(symbol: str):
    """Retrieve OHLCV candles, EMAs, volume, and ATH level for interactive rendering."""
    clean_sym = symbol.split(":")[-1].strip().upper()
    df = datastore.load_bars(clean_sym)
    if df is None or len(df) == 0:
        return jsonify({"error": f"No data for {clean_sym}"}), 404

    # Keep up to 250 bars (1 year) for responsive rendering
    df_window = df.tail(250).copy()
    c = df_window["close"]
    h = df_window["high"]
    v = df_window["volume"]

    # Overall ATH and multi-period highs
    w52_bars = min(len(df["high"]), 252)
    high_52w = float(df["high"].tail(w52_bars).max())
    y2_bars = min(len(df["high"]), 504)
    high_2y = float(df["high"].tail(y2_bars).max())
    ath = float(df["high"].max())

    ema9 = c.ewm(span=9, adjust=False).mean()
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean() if len(c) >= 50 else pd.Series(0.0, index=c.index)

    candles = []
    volumes = []
    ema9_pts = []
    ema20_pts = []
    ema50_pts = []
    ema200_pts = []

    for dt, row in df_window.iterrows():
        t_str = str(dt)[:10]
        o_val = float(row["open"])
        c_val = float(row["close"])
        candles.append({
            "time": t_str,
            "open": o_val,
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": c_val,
        })
        volumes.append({
            "time": t_str,
            "value": float(row["volume"]),
            "color": "rgba(16, 185, 129, 0.4)" if c_val >= o_val else "rgba(239, 68, 68, 0.4)",
        })
        ema9_pts.append({"time": t_str, "value": round(float(ema9.loc[dt]), 2)})
        ema20_pts.append({"time": t_str, "value": round(float(ema20.loc[dt]), 2)})
        ema50_pts.append({"time": t_str, "value": round(float(ema50.loc[dt]), 2)})
        if len(c) >= 50 and float(ema200.loc[dt]) > 0:
            ema200_pts.append({"time": t_str, "value": round(float(ema200.loc[dt]), 2)})

    last_c = float(c.iloc[-1])
    prev_c = float(c.iloc[-2]) if len(c) >= 2 else last_c
    pct_chg = ((last_c - prev_c) / prev_c * 100.0) if prev_c > 0 else 0.0

    exch_map = cse.get_exchange_map()
    exch = exch_map.get(clean_sym, "NASDAQ")
    contraction = contraction_engine.compute_latest_contraction(df)
    overlays = contraction_engine.compute_chart_overlays(df, window=250)
    undercut = undercut_detectors.compute_latest_pivot_low_undercut_state(df)

    return jsonify({
        "symbol": clean_sym,
        "exchange": exch,
        "high_52w": round(high_52w, 2),
        "high_2y": round(high_2y, 2),
        "ath": round(ath, 2),
        "last_close": round(last_c, 2),
        "pct_change": round(pct_chg, 2),
        "candles": candles,
        "volumes": volumes,
        "ema9": ema9_pts,
        "ema20": ema20_pts,
        "ema50": ema50_pts,
        "ema200": ema200_pts,
        "contraction": contraction,
        "overlays": overlays,
        "undercut": undercut,
    })


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    """Trigger background re-computation of snapshot from latest bars."""
    df = get_cached_snapshot(force_refresh=True)
    return jsonify({"status": "ok", "total_symbols": len(df)})


def main():
    parser = argparse.ArgumentParser(description="Trend & Alignment Screener Studio Server")
    parser.add_argument("--port", type=int, default=PORT, help="Port to listen on (default 8793)")
    parser.add_argument("--refresh", action="store_true", help="Force refresh snapshot on startup")
    args = parser.parse_args()

    print(f"[*] Starting Trend & Alignment Screener Studio on http://127.0.0.1:{args.port}...")
    # Preload snapshot
    get_cached_snapshot(force_refresh=args.refresh)
    app.run(host="127.0.0.1", port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
