#!/usr/bin/env python3
"""serve_watchlist.py — Universal Chart Viewer, Ratio Analyzer & Organized Watchlist Manager.

Institutional 3-pane web workspace (running on port 8789) for organizing multi-group
watchlists and viewing interactive charts across all asset classes in the EP universe:
- Universal Asset Support:
  1. Individual Stocks (Institutional Active Universe meeting ADR >= 2%, $Vol >= $20M, Price >= $5, 50d Vol >= 750k/100k)
  2. SPDR & Sector/Industry ETFs (XBI, XLK, SMH, IGV, XLV, XLF, XLE, KRE, SPY, QQQ, IWM, etc.)
  3. Sectors (154 equal-weighted composite OHLCV indices built from liquid constituent stocks)
  4. Themes (187 equal-weighted composite OHLCV indices built from liquid constituent stocks)
  5. Universal Ratio Charts (Part A ÷ Part B where Part A and Part B can be ANY Stock, SPDR ETF,
     Sector, or Theme — e.g., NVDA ÷ SMH, XBI ÷ SPY, SECTOR:Biotechnology ÷ XBI, THEME:AI ÷ QQQ)
- Organized Watchlist System:
  - Create, rename, reorder, and delete named watchlist groups/folders
  - Add/remove stocks, ETFs, sectors, themes, or saved ratio pairs to any watchlist
  - Assign color flags (Red, Amber, Green, Blue, Purple) and custom notes per watchlist item
  - Export any watchlist to TradingView format
- Toggleable Info & Performance Panel:
  - Multi-timeframe returns (1D, 1W, 1M, 3M, 6M, YTD, 1Y), Alpha vs SPY/QQQ, RS Score,
    Stage 2 trend template, ADR%, 52-week high/low distance, and MA alignment
  - In Ratio Mode: side-by-side performance comparison of Numerator (Part A) vs Denominator (Part B)
    plus the Ratio curve's own returns and trend posture
  - Constituent leader tables for Sectors, Themes, and ETFs (click any constituent to inspect)
  - Recent Strong EP Events from datastore with gap %, RVOL, V2 ML scores, and strategy tiers
- Chart Engine:
  - Candlestick & Volume + 20D Vol MA
  - Configurable EMAs/SMAs (8 EMA, 10 EMA, 20 EMA, 21 EMA, 50 SMA, 200 SMA) + RS Line vs SPY
  - Larsson Line Ribbon (Yellow / Blue / Gray polygon fill + dynamic fastest EMA span)
  - Automatic markers for Recent Strong EP Events directly on the chart
  - Interactive Drawing Tools (Trendline, Ray, Horizontal Line, Fib Retracement, Box, % Measure)
"""
from __future__ import annotations

import argparse
import asyncio
from collections import OrderedDict
import csv
import datetime as dt
import gc
import json
import logging
import math
import os
import pickle
import re
import sys
import threading

logger = logging.getLogger("serve_watchlist")
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify as _flask_jsonify, render_template_string, request

import config
import datastore
import ep_catalyst_enricher
import indicators
import labels
import scanner_core
import thematic_engine
import train_all_pivot_models as tap
import train_uptrend_pivot_model as tup
import nq_ml_engine
import dc_contractions

try:
    import yfinance as yf
except ImportError:
    yf = None

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS, PUT, DELETE"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
    return response


def jsonify(*args: Any, **kwargs: Any) -> Any:
    """Strict JSON serializer wrapper guaranteeing zero NaN or Infinity tokens in browser responses."""
    if args and not kwargs:
        if len(args) == 1:
            return _flask_jsonify(nq_ml_engine._sanitize_json_value(args[0]))
        return _flask_jsonify(*[nq_ml_engine._sanitize_json_value(a) for a in args])
    return _flask_jsonify(**{k: nq_ml_engine._sanitize_json_value(v) for k, v in kwargs.items()})

RS_DATA_PATH = Path("data/simulations/rs_universe_scores.parquet")
EP_STUDY_PATH = Path("data/simulations/ep_combined_study_scored.parquet")
OPT_TRADES_PATH = Path("data/simulations/optimized_ep_strategy_trades.parquet")
UPTREND_PIVOT_MODEL_PATH = Path("data/models/uptrend_pivot_high_classifier.pkl")
UPTREND_PIVOT_LOW_MODEL_PATH = Path("data/models/uptrend_pivot_low_classifier.pkl")
DOWNTREND_PIVOT_HIGH_MODEL_PATH = Path("data/models/downtrend_pivot_high_classifier.pkl")
DOWNTREND_PIVOT_LOW_MODEL_PATH = Path("data/models/downtrend_pivot_low_classifier.pkl")
UPTREND_PIVOT_MODEL_V4_PATH = Path("data/models/uptrend_pivot_high_classifier_v4.pkl")
UPTREND_PIVOT_LOW_MODEL_V4_PATH = Path("data/models/uptrend_pivot_low_classifier_v4.pkl")
DOWNTREND_PIVOT_HIGH_MODEL_V4_PATH = Path("data/models/downtrend_pivot_high_classifier_v4.pkl")
DOWNTREND_PIVOT_LOW_MODEL_V4_PATH = Path("data/models/downtrend_pivot_low_classifier_v4.pkl")
MAJOR_UT_TOP_MODEL_PATH = Path("data/models/major_uptrend_reversal_high_classifier.pkl")
MAJOR_DT_BOTTOM_MODEL_PATH = Path("data/models/major_downtrend_reversal_low_classifier.pkl")
EXTREME_PEAK_MODEL_PATH = Path("data/models/ep_extreme_peak_classifier.pkl")
WATCHLISTS_FILE = Path("data/user_watchlists.json")
CHART_SETTINGS_FILE = Path("data/watchlist_chart_settings.json")
ANNOTATIONS_DIR = Path("data/annotations")
ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = Path("data")
LOGS_DIR = Path("logs")
FUTURES_WICKLESS_LOG_CSV = DATA_DIR / "futures_wickless_pivot_detections.csv"
FUTURES_WICKLESS_LOG_TXT = LOGS_DIR / "futures_wickless_pivots.log"
_WICKLESS_LOG_LOCK = threading.Lock()
_LOGGED_WICKLESS_KEYS: Set[Tuple[Any, ...]] = set()


def _is_test_environment(record: Optional[Dict[str, Any]] = None) -> bool:
    if record and "unittest" in str(record.get("source", "")).lower():
        return True
    if os.environ.get("EP_TEST_RUN") == "1":
        return True
    argv_str = " ".join(sys.argv).lower()
    return bool("unittest" in argv_str or "pytest" in argv_str or "test_" in argv_str)


def _get_active_wickless_paths(record: Optional[Dict[str, Any]] = None) -> Tuple[Path, Path]:
    if _is_test_environment(record):
        return DATA_DIR / "test_futures_wickless_pivot_detections.csv", LOGS_DIR / "test_futures_wickless_pivots.log"
    return FUTURES_WICKLESS_LOG_CSV, FUTURES_WICKLESS_LOG_TXT


def log_futures_wickless_detection(record: Dict[str, Any]) -> Dict[str, Any]:
    """Appends an exact real-time wickless pivot detection to data/futures_wickless_pivot_detections.csv
    and logs/futures_wickless_pivots.log with exact detection time (local + ET) and exact price level.
    Thread-safe and debounced per (symbol, interval, bar_time, direction, exact_price)."""
    now_local = dt.datetime.now()
    try:
        now_et = dt.datetime.now(ZoneInfo("America/New_York"))
    except Exception:
        now_et = now_local

    ts_local_str = now_local.strftime("%Y-%m-%d %H:%M:%S")
    ts_et_str = now_et.strftime("%Y-%m-%d %H:%M:%S ET")

    sym = str(record.get("symbol", "NQ=F")).strip().upper()
    interval = str(record.get("interval", record.get("timeframe", "15m"))).strip().lower()
    piv_type = str(record.get("pivot_type", "WL High")).strip()
    direction = str(record.get("direction", "SHORT" if "high" in piv_type.lower() else "LONG")).strip().upper()

    try:
        det_lvl = round(float(record.get("exact_detection_level", record.get("trigger_price", record.get("earliest_price", record.get("extreme_price", 0.0))))), 2)
    except Exception:
        det_lvl = 0.0

    touch_time_et = str(record.get("touch_time_et", record.get("earliest_time", ""))).strip()
    bar_time = str(record.get("bar_time", record.get("time_str", record.get("date", "")))).strip()

    try:
        prob_pct = round(float(record.get("prob_pct", 0.0)), 1)
    except Exception:
        prob_pct = 0.0

    try:
        thr_pct = round(float(record.get("threshold_pct", record.get("threshold", 50.0))), 1)
    except Exception:
        thr_pct = 50.0

    try:
        cur_px = round(float(record.get("current_price", record.get("close", det_lvl))), 2)
    except Exception:
        cur_px = det_lvl

    mfe_pts = record.get("mfe_pts", record.get("mfe_target_pts"))
    mae_pts = record.get("mae_pts", record.get("mae_stop_pts"))
    mfe_str = f"{float(mfe_pts):+.1f}" if mfe_pts is not None and str(mfe_pts).strip() != "" and not pd.isna(mfe_pts) else ""
    mae_str = f"{float(mae_pts):-.1f}" if mae_pts is not None and str(mae_pts).strip() != "" and not pd.isna(mae_pts) else ""

    src = str(record.get("source", "Realtime Chart Detection")).strip()

    target_csv, target_txt = _get_active_wickless_paths(record)

    dedup_key = (sym, interval, bar_time, direction, det_lvl)
    with _WICKLESS_LOG_LOCK:
        if dedup_key in _LOGGED_WICKLESS_KEYS:
            return {"status": "already_logged", "symbol": sym, "dedup_key": str(dedup_key)}
        _LOGGED_WICKLESS_KEYS.add(dedup_key)

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)

        csv_exists = target_csv.exists()
        with open(target_csv, "a", newline="", encoding="utf-8") as f_csv:
            writer = csv.writer(f_csv)
            if not csv_exists or target_csv.stat().st_size == 0:
                writer.writerow([
                    "detection_time_local",
                    "detection_time_et",
                    "symbol",
                    "interval",
                    "pivot_type",
                    "direction",
                    "exact_detection_level",
                    "touch_time_et",
                    "bar_time",
                    "prob_pct",
                    "threshold_pct",
                    "current_price",
                    "mfe_pts",
                    "mae_pts",
                    "source"
                ])
            writer.writerow([
                ts_local_str,
                ts_et_str,
                sym,
                interval,
                piv_type,
                direction,
                f"{det_lvl:.2f}",
                touch_time_et,
                bar_time,
                f"{prob_pct:.1f}",
                f"{thr_pct:.1f}",
                f"{cur_px:.2f}",
                mfe_str,
                mae_str,
                src
            ])

        log_line = (
            f"[{ts_local_str} Local | {ts_et_str}] ⚡ REAL-TIME WICKLESS DETECTION: {sym} ({interval.upper()}) "
            f"{piv_type} ({direction}) @ {det_lvl:.2f} | Prob: {prob_pct:.1f}% (≥ {thr_pct:.1f}%) "
            f"| Touch: {touch_time_et or 'N/A'} | Bar: {bar_time} "
            f"| MFE: {mfe_str or 'N/A'} pt, MAE: {mae_str or 'N/A'} pt | Source: {src}\n"
        )
        with open(target_txt, "a", encoding="utf-8") as f_txt:
            f_txt.write(log_line)

    logger.info(f"⚡ Documented real-time Wickless Pivot: {sym} {piv_type} @ {det_lvl} to {target_csv}")
    return {
        "status": "ok",
        "detection_time_local": ts_local_str,
        "detection_time_et": ts_et_str,
        "symbol": sym,
        "interval": interval,
        "pivot_type": piv_type,
        "direction": direction,
        "exact_detection_level": det_lvl,
        "bar_time": bar_time,
        "touch_time_et": touch_time_et,
        "prob_pct": prob_pct,
        "threshold_pct": thr_pct,
        "current_price": cur_px,
        "mfe_pts": mfe_pts,
        "mae_pts": mae_pts,
        "source": src,
        "file_csv": str(target_csv),
        "file_log": str(target_txt),
        "csv_path": str(target_csv),
    }

DEFAULT_CHART_SETTINGS = {
    "ema_visible": [False, True, True, False],
    "ema_spans": [8, 10, 20, 21],
    "sma_visible": [True, True],
    "sma_spans": [50, 200],
    "volume_visible": True,
    "rs_line_visible": True,
    "larsson_visible": True,
    "larsson_span": 32,
    "ep_markers_visible": True,
    "climax_markers_visible": True,
    "pivot_low_markers_visible": True,
    "major_rev_markers_visible": True,
    "hl_floor_markers_visible": True,
    "ll_ceiling_markers_visible": True,
    "pivot_intrabar_price_visible": True,
    "pivot_zoom_text_visible": True,
    "auto_vol_thresh": False,
    "climax_thresh": 50,
    "per_model_thresholds": {
        "ut_high": 55,
        "ut_low": 45,
        "dt_high": 55,
        "dt_low": 50,
        "maj_ut_top": 50,
        "maj_dt_low": 50,
        "hl_floor": 55,
        "ll_ceiling": 55,
    },
    "pivot_model_ver": "wickless",
    "futures_model_mode": "wickless",
    "futures_pivot_email": True,
    "stock_pivot_email": False,
    "history_window": "2y",
}


def load_watchlist_chart_settings() -> Dict[str, Any]:
    """Loads persistent chart settings from data/watchlist_chart_settings.json, falling back to defaults."""
    if CHART_SETTINGS_FILE.exists():
        try:
            with open(CHART_SETTINGS_FILE, "r") as f:
                saved = json.load(f)
            merged = dict(DEFAULT_CHART_SETTINGS)
            if isinstance(saved, dict):
                merged.update(saved)
                if isinstance(saved.get("per_model_thresholds"), dict):
                    pm = dict(DEFAULT_CHART_SETTINGS["per_model_thresholds"])
                    pm.update(saved["per_model_thresholds"])
                    merged["per_model_thresholds"] = pm
            return merged
        except Exception:
            pass
    return dict(DEFAULT_CHART_SETTINGS)


def save_watchlist_chart_settings(updates: Dict[str, Any]) -> Dict[str, Any]:
    """Updates and saves persistent chart settings to data/watchlist_chart_settings.json."""
    cur = load_watchlist_chart_settings()
    if isinstance(updates, dict):
        for k, v in updates.items():
            if k == "per_model_thresholds" and isinstance(v, dict):
                cur_pm = dict(cur.get("per_model_thresholds", {}))
                cur_pm.update(v)
                cur["per_model_thresholds"] = cur_pm
            else:
                cur[k] = v
    CHART_SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(CHART_SETTINGS_FILE, "w") as f:
            json.dump(cur, f, indent=2)
    except Exception:
        pass
    return cur

# Curated SPDR & Major Sector/Theme ETF Metadata
SPDR_ETF_META: Dict[str, Dict[str, str]] = {
    "SPY": {"name": "SPDR S&P 500 ETF Trust", "category": "Market Benchmark", "focus": "S&P 500 Large Cap"},
    "QQQ": {"name": "Invesco QQQ Trust", "category": "Market Benchmark", "focus": "Nasdaq 100 Growth / Tech"},
    "NQ=F": {"name": "E-mini Nasdaq-100 Futures (Continuous 15m/1h/4h/1D)", "category": "Index Futures", "focus": "Nasdaq-100 CME Globex"},
    "MNQ=F": {"name": "Micro E-mini Nasdaq-100 Futures (Continuous)", "category": "Index Futures", "focus": "Micro Nasdaq-100 CME Globex"},
    "GC=F": {"name": "Gold Futures (Continuous 15m/1h/4h/1D)", "category": "Commodity Futures", "focus": "Gold COMEX Globex"},
    "MGC=F": {"name": "Micro Gold Futures (Continuous 15m/1h/4h/1D)", "category": "Commodity Futures", "focus": "Micro Gold COMEX Globex"},
    "CL=F": {"name": "Crude Oil WTI Futures (Continuous 15m/1h/4h/1D)", "category": "Commodity Futures", "focus": "WTI Crude Oil NYMEX Globex"},
    "MCL=F": {"name": "Micro WTI Crude Oil Futures (Continuous 15m/1h/4h/1D)", "category": "Commodity Futures", "focus": "Micro Crude Oil NYMEX Globex"},
    "BTC=F": {"name": "CME Bitcoin Futures (Continuous 15m/1h/4h/1D)", "category": "Crypto Futures", "focus": "Bitcoin CME Globex"},
    "MBT=F": {"name": "Micro Bitcoin Futures (Continuous 15m/1h/4h/1D)", "category": "Crypto Futures", "focus": "Micro Bitcoin CME Globex"},
    "SI=F": {"name": "Silver Futures (Continuous 15m/1h/4h/1D)", "category": "Commodity Futures", "focus": "Silver COMEX Globex"},
    "SIL=F": {"name": "Micro Silver Futures (Continuous 15m/1h/4h/1D)", "category": "Commodity Futures", "focus": "Micro Silver COMEX Globex"},
    "IWM": {"name": "iShares Russell 2000 ETF", "category": "Market Benchmark", "focus": "Small Cap 2000"},
    "DIA": {"name": "SPDR Dow Jones Industrial Average ETF", "category": "Market Benchmark", "focus": "Dow 30 Industrials"},
    "MDY": {"name": "SPDR S&P MidCap 400 ETF Trust", "category": "Market Benchmark", "focus": "MidCap 400"},
    "RSP": {"name": "Invesco S&P 500 Equal Weight ETF", "category": "Market Benchmark", "focus": "S&P 500 Equal Weight"},
    # Select Sector SPDRs
    "XLK": {"name": "Technology Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Technology"},
    "XLV": {"name": "Health Care Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Healthcare"},
    "XLF": {"name": "Financial Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Financials"},
    "XLE": {"name": "Energy Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Energy"},
    "XLI": {"name": "Industrial Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Industrials"},
    "XLY": {"name": "Consumer Discretionary Select Sector SPDR", "category": "SPDR Sector", "focus": "Consumer Discretionary"},
    "XLP": {"name": "Consumer Staples Select Sector SPDR", "category": "SPDR Sector", "focus": "Consumer Staples"},
    "XLC": {"name": "Communication Services Select Sector SPDR", "category": "SPDR Sector", "focus": "Communication Services"},
    "XLB": {"name": "Materials Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Basic Materials"},
    "XLRE": {"name": "Real Estate Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Real Estate"},
    "XLU": {"name": "Utilities Select Sector SPDR Fund", "category": "SPDR Sector", "focus": "Utilities"},
    # SPDR Industry ETFs
    "XBI": {"name": "SPDR S&P Biotech ETF", "category": "SPDR Industry", "focus": "Biotechnology", "linked_sector": "Biotechnology"},
    "XOP": {"name": "SPDR S&P Oil & Gas Exploration & Prod ETF", "category": "SPDR Industry", "focus": "Oil & Gas E&P", "linked_sector": "Oil & Gas E&P"},
    "XME": {"name": "SPDR S&P Metals & Mining ETF", "category": "SPDR Industry", "focus": "Metals & Mining", "linked_theme": "Metals & Mining"},
    "XAR": {"name": "SPDR S&P Aerospace & Defense ETF", "category": "SPDR Industry", "focus": "Aerospace & Defense", "linked_sector": "Aerospace & Defense"},
    "XHB": {"name": "SPDR S&P Homebuilders ETF", "category": "SPDR Industry", "focus": "Homebuilding", "linked_sector": "Residential Construction"},
    "XRT": {"name": "SPDR S&P Retail ETF", "category": "SPDR Industry", "focus": "Retail", "linked_theme": "Consumer Retail"},
    "KRE": {"name": "SPDR S&P Regional Banking ETF", "category": "SPDR Industry", "focus": "Regional Banks", "linked_sector": "Banks - Regional"},
    "KBE": {"name": "SPDR S&P Bank ETF", "category": "SPDR Industry", "focus": "Banking", "linked_sector": "Banks - Regional"},
    "XSD": {"name": "SPDR S&P Semiconductor ETF", "category": "SPDR Industry", "focus": "Semiconductors", "linked_sector": "Semiconductors"},
    "XSW": {"name": "SPDR S&P Software & Services ETF", "category": "SPDR Industry", "focus": "Software", "linked_sector": "Software - Application"},
    "XHE": {"name": "SPDR S&P Health Care Equipment ETF", "category": "SPDR Industry", "focus": "Medical Devices", "linked_sector": "Medical Devices"},
    "XPH": {"name": "SPDR S&P Pharmaceuticals ETF", "category": "SPDR Industry", "focus": "Pharmaceuticals", "linked_sector": "Drug Manufacturers - Specialty & Generic"},
    "XES": {"name": "SPDR S&P Oil & Gas Equipment & Services", "category": "SPDR Industry", "focus": "Oil & Gas Equipment", "linked_sector": "Oil & Gas Equipment & Services"},
    # Key Thematic & Industry ETFs
    "SMH": {"name": "VanEck Semiconductor ETF", "category": "Industry ETF", "focus": "Semiconductors", "linked_sector": "Semiconductors"},
    "SOXX": {"name": "iShares Semiconductor ETF", "category": "Industry ETF", "focus": "Semiconductors", "linked_sector": "Semiconductors"},
    "IGV": {"name": "iShares Expanded Tech-Software Sector ETF", "category": "Industry ETF", "focus": "Enterprise Software", "linked_sector": "Software - Infrastructure"},
    "IBB": {"name": "iShares Biotechnology ETF", "category": "Industry ETF", "focus": "Biotechnology", "linked_sector": "Biotechnology"},
    "ARKK": {"name": "ARK Innovation ETF", "category": "Industry ETF", "focus": "Disruptive Innovation"},
    "ITA": {"name": "iShares U.S. Aerospace & Defense ETF", "category": "Industry ETF", "focus": "Aerospace & Defense", "linked_sector": "Aerospace & Defense"},
    "ITB": {"name": "iShares U.S. Home Construction ETF", "category": "Industry ETF", "focus": "Homebuilders", "linked_sector": "Residential Construction"},
    "TAN": {"name": "Invesco Solar ETF", "category": "Industry ETF", "focus": "Solar Energy", "linked_sector": "Solar"},
    "URA": {"name": "Global X Uranium ETF", "category": "Industry ETF", "focus": "Uranium & Nuclear", "linked_theme": "Uranium & Nuclear"},
    "GDX": {"name": "VanEck Gold Miners ETF", "category": "Industry ETF", "focus": "Gold Miners", "linked_sector": "Gold"},
    "SIL": {"name": "Global X Silver Miners ETF", "category": "Industry ETF", "focus": "Silver Miners", "linked_sector": "Silver"},
    "COPX": {"name": "Global X Copper Miners ETF", "category": "Industry ETF", "focus": "Copper Miners", "linked_sector": "Copper"},
    "OIH": {"name": "VanEck Oil Services ETF", "category": "Industry ETF", "focus": "Oil Services", "linked_sector": "Oil & Gas Equipment & Services"},
    "HACK": {"name": "ETFMG Prime Cyber Security ETF", "category": "Industry ETF", "focus": "Cybersecurity", "linked_theme": "Cybersecurity"},
    "BOTZ": {"name": "Global X Robotics & Artificial Intelligence ETF", "category": "Industry ETF", "focus": "Robotics & AI", "linked_theme": "Artificial Intelligence"},
    # Institutional Sub-Industry & Thematic ETFs (Amir 44-Group Suite)
    "IGF": {"name": "iShares Global Infrastructure ETF", "category": "Infrastructure", "focus": "Global Infrastructure Assets", "linked_sector": "Infrastructure"},
    "PHO": {"name": "Invesco Water Resources ETF", "category": "Clean Tech & Resources", "focus": "Water Purification & Infrastructure", "linked_sector": "Utilities - Regulated Water"},
    "USO": {"name": "United States Oil Fund", "category": "Commodity", "focus": "Crude Oil", "linked_theme": "Crude Oil"},
    "FCG": {"name": "First Trust Natural Gas ETF", "category": "Energy & Resources", "focus": "Natural Gas E&P", "linked_sector": "Oil & Gas E&P"},
    "WCLD": {"name": "WisdomTree Cloud Computing Fund", "category": "Technology", "focus": "Cloud Tech", "linked_theme": "Cloud Computing"},
    "IHI": {"name": "iShares U.S. Medical Devices ETF", "category": "Healthcare", "focus": "Med-Tech & Surgical Equipment", "linked_sector": "Medical Devices"},
    "BUG": {"name": "Global X Cybersecurity ETF", "category": "Technology", "focus": "Pure Cybersecurity Software", "linked_theme": "Cybersecurity"},
    "TLT": {"name": "iShares 20+ Year Treasury Bond ETF", "category": "Fixed Income / Macro", "focus": "20+ Year Treasury Bonds", "linked_sector": "Bonds"},
    "CLOU": {"name": "Global X Cloud Computing ETF", "category": "Technology", "focus": "Cloud Infrastructure & SaaS", "linked_theme": "Cloud Computing"},
    "IHF": {"name": "iShares U.S. Healthcare Providers ETF", "category": "Healthcare", "focus": "Health Care Providers", "linked_sector": "Healthcare Plans"},
    "PBJ": {"name": "Invesco Dynamic Food & Beverage ETF", "category": "Consumer", "focus": "Food & Beverage", "linked_sector": "Packaged Foods"},
    "XHS": {"name": "SPDR S&P Health Care Services ETF", "category": "Healthcare", "focus": "Healthcare Facilities & Services", "linked_sector": "Medical Care Facilities"},
    "SCHH": {"name": "Schwab U.S. REIT ETF", "category": "Real Estate", "focus": "U.S. REITs", "linked_sector": "Real Estate"},
    "IBUY": {"name": "Amplify Online Retail ETF", "category": "Consumer & Tech", "focus": "Global E-commerce", "linked_sector": "Internet Retail"},
    "KIE": {"name": "SPDR S&P Insurance ETF", "category": "Financials", "focus": "Insurance", "linked_sector": "Insurance - Diversified"},
    "PPH": {"name": "VanEck Pharmaceutical ETF", "category": "Healthcare", "focus": "Large-Cap Pharmaceutical", "linked_sector": "Drug Manufacturers - General"},
    "PEJ": {"name": "Invesco Dynamic Leisure and Entertainment ETF", "category": "Consumer", "focus": "Leisure & Travel", "linked_sector": "Leisure"},
    "BETZ": {"name": "Roundhill Sports Betting & iGaming ETF", "category": "Consumer & Tech", "focus": "Sports Betting & iGaming", "linked_sector": "Gambling"},
    "IPAY": {"name": "Amplify Mobile Payments ETF", "category": "Fintech & Payments", "focus": "Digital Payments & Fintech", "linked_theme": "Fintech & Payments"},
    "EWZ": {"name": "iShares MSCI Brazil ETF", "category": "International", "focus": "Brazilian Equities", "linked_sector": "International Equities"},
    "SHLD": {"name": "Global X Defense Tech ETF", "category": "Industrials & Tech", "focus": "Global Defense Tech", "linked_sector": "Aerospace & Defense"},
    "PBE": {"name": "Invesco Dynamic Biotechnology & Genome ETF", "category": "Healthcare", "focus": "Dynamic Biotech", "linked_sector": "Biotechnology"},
    "CIBR": {"name": "First Trust NASDAQ Cybersecurity ETF", "category": "Technology", "focus": "Cybersecurity Software & Infra", "linked_theme": "Cybersecurity"},
    "ILF": {"name": "iShares Latin America 40 ETF", "category": "International", "focus": "Latin America 40", "linked_sector": "International Equities"},
    "AMLP": {"name": "ALPS Alerian MLP ETF", "category": "Energy & Infrastructure", "focus": "Energy MLPs & Pipelines", "linked_sector": "Oil & Gas Midstream"},
    "FFTY": {"name": "Innovator IBD 50 ETF", "category": "Growth Leadership", "focus": "IBD 50 Growth Momentum", "linked_theme": "Momentum Leadership"},
    "GENZ": {"name": "VanEck Video Gaming and eSports ETF", "category": "Consumer & Tech", "focus": "Global Gaming & Casinos", "linked_theme": "Gaming & eSports"},
    "KCE": {"name": "SPDR S&P Capital Markets ETF", "category": "Financials", "focus": "Capital Markets & Financial Services", "linked_sector": "Capital Markets"},
    "UFO": {"name": "Procure Space ETF", "category": "Industrials & Tech", "focus": "Space Industry", "linked_theme": "Space Economy"},
    "MOO": {"name": "VanEck Agribusiness ETF", "category": "Agriculture & Resources", "focus": "Global Agricultural Producers", "linked_sector": "Agricultural Inputs"},
    "ARKG": {"name": "ARK Genomic Revolution ETF", "category": "Healthcare & Innovation", "focus": "ARK Genomics", "linked_sector": "Biotechnology"},
    "IYT": {"name": "iShares U.S. Transportation ETF", "category": "Industrials", "focus": "Transportation", "linked_sector": "Integrated Freight & Logistics"},
}

# In-memory caches
_RS_DF: Optional[pd.DataFrame] = None
_EP_DF: Optional[pd.DataFrame] = None
_OPT_DF: Optional[pd.DataFrame] = None
_EXTREME_PEAK_MODEL: Optional[Dict[str, Any]] = None
_NAMES_MAP: Dict[str, str] = {}
_ETF_SET: set[str] = set()
_COMPOSITE_BAR_CACHE: Dict[str, Tuple[float, pd.DataFrame, List[str]]] = {}
_CATALOG_CACHE: Optional[Tuple[float, Dict[str, Any]]] = None
_ACTIVE_UNIVERSE_SET: Optional[Set[str]] = None


def get_active_universe_symbols() -> Set[str]:
    """Returns the institutional active (filtered) universe set using our settings:
    50d avg vol >= 750k (or $vol >= $20M and vol >= 100k), price >= $5.0,
    dollar volume >= $20M, ADR >= 2.0%, and market cap >= $150M.
    Curated ETFs and futures are always included."""
    global _ACTIVE_UNIVERSE_SET
    if _ACTIVE_UNIVERSE_SET is not None:
        return _ACTIVE_UNIVERSE_SET
    import universe as uni
    act = uni.active_symbols()
    if act:
        _ACTIVE_UNIVERSE_SET = set(act)
        return _ACTIVE_UNIVERSE_SET
    # Fallback to RS scores parquet if universe_active.csv is missing
    rs_df = get_rs_df()
    if not rs_df.empty and "symbol" in rs_df.columns:
        _ACTIVE_UNIVERSE_SET = set(rs_df["symbol"].dropna().astype(str)) | uni.CURATED_ETFS | uni.FUTURES_SYMBOLS
        return _ACTIVE_UNIVERSE_SET
    return set()


def get_etf_constituent_symbols(sym: str, active_only: bool = True) -> List[str]:
    """Resolves all constituent common-stock symbols for a given SPDR / Industry / Sector ETF,
    filtered to our institutional active universe (meeting ADR, volume, and price criteria)."""
    import universe as uni
    labels.load()
    sym_up = sym.strip().upper()
    active_set = get_active_universe_symbols() if active_only else None
    sym_uni = list(active_set) if active_set else list(labels._SECTOR.keys())
    res: Set[str] = set()

    # 1. Direct SPDR sector matching from labels.SPDR_INDUSTRY (e.g. XLK, XLV, XLF, XLE, etc.)
    if sym_up in labels.SPDR_INDUSTRY:
        members = labels.spdr_members(sym_up, sym_uni)
        if members:
            res.update(members)

    meta = SPDR_ETF_META.get(sym_up, {})
    # 2. Linked sector from metadata (e.g. XBI -> Biotechnology, SMH -> Semiconductors)
    ls = meta.get("linked_sector")
    if ls:
        members = labels.tickers_in_sector(ls)
        if members:
            res.update(members)

    # 3. Linked theme from metadata (e.g. XME -> Metals & Mining, URA -> Uranium & Nuclear)
    lt = meta.get("linked_theme")
    if lt:
        members = labels.tickers_in_theme(lt)
        if members:
            res.update(members)

    # 4. Focus field from metadata (sector or theme fallback)
    f = meta.get("focus")
    if f:
        members = labels.tickers_in_sector(f) or labels.tickers_in_theme(f)
        if members:
            res.update(members)

    # 5. Direct sector name match
    members = labels.tickers_in_sector(sym_up)
    if members:
        res.update(members)

    if active_set:
        res = {s for s in res if s in active_set and not uni.is_future(s)}

    return sorted(res)

# Real-Time TWS Developing Daily Bar & ML Pivot Alert Engine State
_TWS_LOCK = threading.Lock()
_TWS_POLLING_ENABLED: bool = False
_TWS_PORTFOLIO_DEV_BARS: Dict[str, Dict[str, Any]] = {}
_TWS_PIVOT_SCORES: Dict[str, Dict[str, Any]] = {}
_TWS_ALERTS: List[Dict[str, Any]] = []
_TWS_ALERTED_KEYS: set[Tuple[str, str, str]] = set()
_TWS_QUALIFIED_CONTRACTS: Dict[str, Any] = {}
_CACHED_5M_BARS: OrderedDict[str, Optional[pd.DataFrame]] = OrderedDict()
_TWS_STATUS: Dict[str, Any] = {
    "enabled": False,
    "connected": False,
    "source": "off",
    "host": "127.0.0.1",
    "port": 7497,
    "watchlist_name": "Portfolio",
    "watchlist_size": 0,
    "poll_interval_sec": 12.0,
    "last_poll_ts": None,
    "last_poll_time_et": None,
    "last_duration_s": 0.0,
    "consecutive_failures": 0,
    "last_error": None,
    "trading_date": None,
    "use_wickless": True,
    "futures_model_mode": "wickless",
}
_TWS_THREAD: Optional[threading.Thread] = None
_TWS_WAKE_EVENT = threading.Event()



def _clean_val(v: Any, default: Any = None) -> Any:
    """Safely convert numpy/pandas scalars and NaNs into JSON-clean Python primitives."""
    if v is None:
        return default
    if isinstance(v, (float, np.floating)):
        if math.isnan(v) or math.isinf(v):
            return default
        return float(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if pd.isna(v):
        return default
    return v


def load_universe_metadata() -> None:
    global _NAMES_MAP, _ETF_SET
    if not _NAMES_MAP and config.UNIVERSE_FILE.exists():
        try:
            udf = pd.read_csv(config.UNIVERSE_FILE)
            _NAMES_MAP = dict(zip(udf["symbol"].astype(str), udf["name"].fillna("").astype(str)))
            if "etf" in udf.columns:
                _ETF_SET = set(udf[udf["etf"] == True]["symbol"].astype(str).tolist())
        except Exception as e:
            print(f"Warning: could not load universe metadata: {e}")
    _ETF_SET.update(SPDR_ETF_META.keys())


def get_rs_df() -> pd.DataFrame:
    global _RS_DF
    if _RS_DF is None:
        if RS_DATA_PATH.exists():
            try:
                _RS_DF = pd.read_parquet(RS_DATA_PATH)
            except Exception as e:
                print(f"Warning: could not read {RS_DATA_PATH}: {e}")
                _RS_DF = pd.DataFrame()
        else:
            _RS_DF = pd.DataFrame()
    return _RS_DF


def get_ep_df() -> pd.DataFrame:
    global _EP_DF
    if _EP_DF is None:
        if EP_STUDY_PATH.exists():
            try:
                _EP_DF = pd.read_parquet(EP_STUDY_PATH)
            except Exception as e:
                print(f"Warning: could not read {EP_STUDY_PATH}: {e}")
                _EP_DF = pd.DataFrame()
        else:
            _EP_DF = pd.DataFrame()
    return _EP_DF


def get_opt_df() -> pd.DataFrame:
    global _OPT_DF
    if _OPT_DF is None:
        if OPT_TRADES_PATH.exists():
            try:
                _OPT_DF = pd.read_parquet(OPT_TRADES_PATH)
            except Exception as e:
                print(f"Warning: could not read {OPT_TRADES_PATH}: {e}")
                _OPT_DF = pd.DataFrame()
        else:
            _OPT_DF = pd.DataFrame()
    return _OPT_DF


_PIVOT_MODELS_CACHE: Dict[str, Any] = {}


def get_extreme_peak_model() -> Optional[Dict[str, Any]]:
    global _EXTREME_PEAK_MODEL
    if _EXTREME_PEAK_MODEL is None:
        target_path = UPTREND_PIVOT_MODEL_PATH if UPTREND_PIVOT_MODEL_PATH.exists() else EXTREME_PEAK_MODEL_PATH
        if target_path.exists():
            try:
                _EXTREME_PEAK_MODEL = joblib.load(target_path)
            except Exception as e:
                print(f"Warning: could not load {target_path}: {e}")
                _EXTREME_PEAK_MODEL = None
    return _EXTREME_PEAK_MODEL


def get_all_pivot_models(model_ver: str = "v3") -> Dict[str, Any]:
    """Lazily loads all 6 structural & major trend-reversal swing-pivot classifiers for the requested version ('v3' or 'v4')."""
    global _PIVOT_MODELS_CACHE
    ver = "v4" if str(model_ver or "v3").strip().lower().startswith("v4") else "v3"
    if ver not in _PIVOT_MODELS_CACHE or not isinstance(_PIVOT_MODELS_CACHE.get(ver), dict):
        _PIVOT_MODELS_CACHE[ver] = {}
    bucket = _PIVOT_MODELS_CACHE[ver]

    path_pairs = (
        [
            ("ut_high", UPTREND_PIVOT_MODEL_V4_PATH if UPTREND_PIVOT_MODEL_V4_PATH.exists() else UPTREND_PIVOT_MODEL_PATH),
            ("ut_low", UPTREND_PIVOT_LOW_MODEL_V4_PATH if UPTREND_PIVOT_LOW_MODEL_V4_PATH.exists() else UPTREND_PIVOT_LOW_MODEL_PATH),
            ("dt_high", DOWNTREND_PIVOT_HIGH_MODEL_V4_PATH if DOWNTREND_PIVOT_HIGH_MODEL_V4_PATH.exists() else DOWNTREND_PIVOT_HIGH_MODEL_PATH),
            ("dt_low", DOWNTREND_PIVOT_LOW_MODEL_V4_PATH if DOWNTREND_PIVOT_LOW_MODEL_V4_PATH.exists() else DOWNTREND_PIVOT_LOW_MODEL_PATH),
            ("maj_ut_top", MAJOR_UT_TOP_MODEL_PATH),
            ("maj_dt_low", MAJOR_DT_BOTTOM_MODEL_PATH),
        ]
        if ver == "v4"
        else [
            ("ut_high", UPTREND_PIVOT_MODEL_PATH),
            ("ut_low", UPTREND_PIVOT_LOW_MODEL_PATH),
            ("dt_high", DOWNTREND_PIVOT_HIGH_MODEL_PATH),
            ("dt_low", DOWNTREND_PIVOT_LOW_MODEL_PATH),
            ("maj_ut_top", MAJOR_UT_TOP_MODEL_PATH),
            ("maj_dt_low", MAJOR_DT_BOTTOM_MODEL_PATH),
        ]
    )
    for key, path in path_pairs:
        if key not in bucket and path.exists():
            try:
                bucket[key] = joblib.load(path)
            except Exception as e:
                print(f"Warning: could not load pivot model {key} ({ver}) from {path}: {e}")
    return bucket


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _extract_snapped_pivot_events(
    sub: pd.DataFrame,
    probs_arr: np.ndarray,
    ex_arr: np.ndarray,
    fb_arr: np.ndarray,
    mask_arr: np.ndarray,
    is_high_pivot: bool,
    pivot_type: str,
) -> List[Dict[str, Any]]:
    """Strictly causal (zero-lookahead) extraction of local-extremum pivot events (down to >=25% for
    dynamic UI threshold filtering). Uses trailing 5-bar window (`center=False`, bars `[i-4..i]` only)
    and snaps 2-bar stall confirmations at `i` to `i-1` only when `i-1` already occurred."""
    events: List[Dict[str, Any]] = []
    sub_dates = list(sub.index)
    highs_arr = sub["high"].to_numpy()
    lows_arr = sub["low"].to_numpy()
    closes_arr = sub["close"].to_numpy() if "close" in sub.columns else (highs_arr if is_high_pivot else lows_arr)
    adr_arr = sub["adr20"].to_numpy()
    rsi_arr = (sub["rsi14_high"] if is_high_pivot else sub["rsi14_low"]).to_numpy()
    roll_ext5 = (
        sub["high"].rolling(5, center=False, min_periods=1).max().to_numpy()
        if is_high_pivot
        else sub["low"].rolling(5, center=False, min_periods=1).min().to_numpy()
    )

    last_idx = -999
    for i, idx_dt in enumerate(sub_dates):
        pr = float(probs_arr[i])
        if pr < 0.25 or not mask_arr[i]:
            continue
        cur_adr = max(1e-6, float(adr_arr[i]))
        if is_high_pivot:
            loc_max = float(roll_ext5[i])
            is_bar_ext = highs_arr[i] >= loc_max * 0.996
            is_prev_ext = (i > 0) and (highs_arr[i - 1] >= loc_max * 0.998) and (highs_arr[i] >= highs_arr[i - 1] * 0.985)
            if not (is_bar_ext or is_prev_ext):
                continue
            target_idx = (
                (i - 1)
                if (i > 0 and highs_arr[i - 1] > highs_arr[i] and (highs_arr[i - 1] - highs_arr[i]) / cur_adr <= 0.65)
                else i
            )
        else:
            loc_min = float(roll_ext5[i])
            is_bar_ext = lows_arr[i] <= loc_min * 1.004
            is_prev_ext = (i > 0) and (lows_arr[i - 1] <= loc_min * 1.002) and (lows_arr[i] <= lows_arr[i - 1] * 1.015)
            if not (is_bar_ext or is_prev_ext):
                continue
            target_idx = (
                (i - 1)
                if (i > 0 and lows_arr[i - 1] < lows_arr[i] and (lows_arr[i] - lows_arr[i - 1]) / cur_adr <= 0.65)
                else i
            )

        target_dt = sub_dates[target_idx]
        t_str = target_dt.strftime("%Y-%m-%d")
        prec = 4 if abs(float(highs_arr[target_idx])) < 10.0 else 2
        hi_val = round(float(highs_arr[target_idx]), prec)
        lo_val = round(float(lows_arr[target_idx]), prec)
        cl_val = round(float(closes_arr[target_idx]), prec)
        ev_obj = {
            "date": t_str,
            "trigger_date": idx_dt.strftime("%Y-%m-%d"),
            "type": pivot_type,
            "prob_pct": round(pr * 100.0, 1),
            "at_extreme_pct": round(float(ex_arr[i]) * 100.0, 1),
            "at_high_pct": round(float(ex_arr[i]) * 100.0, 1),
            "full_bar_pct": round(float(fb_arr[i]) * 100.0, 1),
            "rsi14": round(float(rsi_arr[target_idx]), 1),
            "high": hi_val,
            "low": lo_val,
            "close": cl_val,
            "intrabar_trigger_price": hi_val if is_high_pivot else lo_val,
            "trigger_prices_by_thr": {},
            "touch_trigger_price": None,
            "time_badge": "Close EOD",
            "earliest_time": "Close EOD",
            "earliest_price": cl_val,
            "extreme_price": hi_val if is_high_pivot else lo_val,
            "detection_mode": "eod_close",
        }

        if events and events[-1]["date"] == t_str:
            if ev_obj["prob_pct"] > events[-1]["prob_pct"]:
                events[-1] = ev_obj
        elif events and (target_idx - last_idx) <= 2:
            if is_high_pivot:
                new_extreme = highs_arr[target_idx] > events[-1]["high"] + 0.35 * cur_adr
            else:
                new_extreme = lows_arr[target_idx] < events[-1]["low"] - 0.35 * cur_adr
            if new_extreme or (ev_obj["prob_pct"] >= events[-1]["prob_pct"] + 8.0):
                events.append(ev_obj)
                last_idx = target_idx
        else:
            events.append(ev_obj)
            last_idx = target_idx

    return events


def _ensure_causal_rma_state(df_source: pd.DataFrame, sub: pd.DataFrame) -> pd.DataFrame:
    """Ensures `sub` carries exact prior-bar close (`prev_close`) and Wilder RMA state
    (`prev_ag{p}`, `prev_al{p}` for p in (14, 9, 5)) computed causally from `df_source`."""
    req_cols = ("prev_close", "prev_ag14", "prev_al14", "prev_ag9", "prev_al9", "prev_ag5", "prev_al5")
    if all(col in sub.columns for col in req_cols):
        return sub
    if "close" not in df_source.columns:
        return sub
    out = sub.copy()
    c = df_source["close"].astype(float)
    delta = c.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    out["prev_close"] = c.shift(1).reindex(sub.index)
    for period in (14, 9, 5):
        alpha = 1.0 / period
        ag = gain.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
        al = loss.ewm(alpha=alpha, min_periods=period, adjust=False).mean()
        out[f"prev_ag{period}"] = ag.shift(1).reindex(sub.index)
        out[f"prev_al{period}"] = al.shift(1).reindex(sub.index)
    return out


def _eval_intrabar_rsi_vec(
    p_cand: np.ndarray,
    big: pd.DataFrame,
    period: int,
    fallback_arr: np.ndarray,
) -> np.ndarray:
    """Evaluates exact causal Wilder's RSI(period) at candidate intrabar price `p_cand`
    using prior-bar close (`prev_close`) and prior-bar RMA gain/loss (`prev_ag{period}`, `prev_al{period}`)."""
    c_col = "prev_close"
    ag_col = f"prev_ag{period}"
    al_col = f"prev_al{period}"
    if c_col not in big.columns or ag_col not in big.columns or al_col not in big.columns:
        return fallback_arr
    prev_c = big[c_col].to_numpy(dtype=float)
    prev_ag = big[ag_col].to_numpy(dtype=float)
    prev_al = big[al_col].to_numpy(dtype=float)
    gain_c = np.maximum(p_cand - prev_c, 0.0)
    loss_c = np.maximum(prev_c - p_cand, 0.0)
    ag_c = (prev_ag * (period - 1.0) + gain_c) / float(period)
    al_c = (prev_al * (period - 1.0) + loss_c) / float(period)
    rsi_c = 100.0 - (100.0 / (1.0 + ag_c / (al_c + 1e-9)))
    return np.where(np.isnan(rsi_c), fallback_arr, rsi_c)


def _enrich_events_with_intrabar_triggers(
    sub: pd.DataFrame,
    events: List[Dict[str, Any]],
    model_bundle: Optional[Dict[str, Any]],
    mask_col: str,
    is_high_pivot: bool,
    n_steps: int = 41,
    symbol: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Vectorized causal intrabar price sweep and true real-time earliest detection:
    - Live developing bars: reads exact timestamp and price from real-time poller alerts (_TWS_ALERTS)
      and developing portfolio bars (_TWS_PORTFOLIO_DEV_BARS).
    - Historical bars with 5-minute data (data/tiingo/bars_5min/): replays intraday 5m bars to pinpoint
      the exact 5m candle and price where the extreme touch and reversal rejection occurred.
    - Historical bars without 5m data: records causal extreme touch price (for Wickless) or EOD close
      (for Full-Bar Reversal).
    - Also computes trigger_prices_by_thr monotonically for user threshold slider filtering.
    """
    if not events or not model_bundle or sub is None or sub.empty:
        return events

    # Clean symbol for 5m file lookup & live cache
    sym_clean = (str(symbol or "").upper().split(":")[0].strip()) if symbol else ""
    df_5m: Optional[pd.DataFrame] = None
    if sym_clean:
        if sym_clean in _CACHED_5M_BARS:
            df_5m = _CACHED_5M_BARS[sym_clean]
            _CACHED_5M_BARS.move_to_end(sym_clean)
        else:
            p_5m = f"data/tiingo/bars_5min/{sym_clean}.parquet"
            if os.path.exists(p_5m):
                try:
                    df_5m = pd.read_parquet(p_5m, columns=["high", "low", "close"]).tail(4000)
                except Exception:
                    try:
                        df_5m = pd.read_parquet(p_5m).tail(4000)
                    except Exception:
                        df_5m = None
            while len(_CACHED_5M_BARS) >= 3:
                _CACHED_5M_BARS.popitem(last=False)
            _CACHED_5M_BARS[sym_clean] = df_5m

    # Live TWS state
    live_dev_b: Optional[Dict[str, Any]] = None
    live_alerts: List[Dict[str, Any]] = []
    if sym_clean:
        with _TWS_LOCK:
            live_dev_b = dict(_TWS_PORTFOLIO_DEV_BARS[sym_clean]) if sym_clean in _TWS_PORTFOLIO_DEV_BARS else None
            live_alerts = [dict(a) for a in _TWS_ALERTS if a.get("symbol") == sym_clean]

    sub = _ensure_causal_rma_state(sub, sub)
    date_to_pos = {dt.strftime("%Y-%m-%d"): idx for idx, dt in enumerate(sub.index)}
    ev_pos = [date_to_pos.get(ev.get("trigger_date") or ev["date"], date_to_pos.get(ev["date"], 0)) for ev in events]
    target_pos = [date_to_pos.get(ev["date"], p) for ev, p in zip(events, ev_pos)]
    m = len(events)

    ev_rep_idx = np.repeat(ev_pos, n_steps)
    big = sub.iloc[ev_rep_idx].copy().reset_index(drop=True)

    lo_arr = sub["low"].to_numpy()[target_pos]
    hi_arr = sub["high"].to_numpy()[target_pos]
    lo_ev_arr = sub["low"].to_numpy()[ev_pos]
    hi_ev_arr = sub["high"].to_numpy()[ev_pos]
    adr_arr = np.maximum(1e-6, sub["adr20"].to_numpy()[ev_pos])

    w_1d = np.linspace(0.0, 1.0, n_steps)
    w = np.tile(w_1d, m)
    lo_rep = np.repeat(lo_arr, n_steps)
    hi_rep = np.repeat(hi_arr, n_steps)
    lo_ev_rep = np.repeat(lo_ev_arr, n_steps)
    hi_ev_rep = np.repeat(hi_ev_arr, n_steps)
    adr_rep = np.repeat(adr_arr, n_steps)

    rsi14_lo = big["rsi14_low"].to_numpy()
    rsi14_hi = big["rsi14_high"].to_numpy()
    rsi9_lo = big["rsi9_low"].to_numpy() if "rsi9_low" in big.columns else rsi14_lo
    rsi9_hi = big["rsi9_high"].to_numpy() if "rsi9_high" in big.columns else rsi14_hi
    rsi5_lo = big["rsi5_low"].to_numpy() if "rsi5_low" in big.columns else rsi14_lo
    rsi5_hi = big["rsi5_high"].to_numpy() if "rsi5_high" in big.columns else rsi14_hi

    if is_high_pivot:
        p_cand = lo_rep + w * (hi_rep - lo_rep)
        dh = (p_cand - hi_ev_rep) / adr_rep
        big["high"] = p_cand
        big["rsi14_high"] = _eval_intrabar_rsi_vec(p_cand, big, 14, rsi14_lo + w * (rsi14_hi - rsi14_lo))
        big["rsi9_high"] = _eval_intrabar_rsi_vec(p_cand, big, 9, rsi9_lo + w * (rsi9_hi - rsi9_lo))
        big["rsi5_high"] = _eval_intrabar_rsi_vec(p_cand, big, 5, rsi5_lo + w * (rsi5_hi - rsi5_lo))
        if "rsi14" in big.columns:
            big["rsi14"] = rsi14_lo + w * (big["rsi14"].to_numpy() - rsi14_lo)
        if "rsi5_vs_rsi14_high_spread" in big.columns:
            big["rsi5_vs_rsi14_high_spread"] = big["rsi5_high"] - big["rsi14_high"]

        for col in [
            "ext_ema8_adr",
            "ext_ema10_adr",
            "ext_ema20_adr",
            "ext_sma50_adr",
            "high_dist_sma50_adr",
            "high_dist_sma200_adr",
            "leg_adr_from_ema10",
            "leg_adr_from_ema20",
            "thrust_1d_adr",
            "thrust_2d_adr",
            "thrust_3d_adr",
            "thrust_5d_adr",
            "thrust_10d_adr",
            "thrust_20d_adr",
            "thrust_40d_adr",
            "breakout_above_10d_adr",
            "breakout_above_20d_adr",
            "open_to_high_adr",
            "dist_to_prior_swing_high_adr",
            "dist_to_prior_swing_low_adr",
            "avwap_from_60d_high_dist_adr",
            "avwap_from_60d_low_dist_adr",
            "inv_rsi75_dist_adr",
            "rs_vs_spy_5d_adr",
            "run_from_60d_low_adr",
            "run_from_120d_low_adr",
        ]:
            if col in big.columns:
                big[col] = big[col].to_numpy() + dh

        if "dist_from_10d_high_adr" in big.columns and "breakout_above_10d_adr" in big.columns:
            big["dist_from_10d_high_adr"] = np.maximum(0.0, -big["breakout_above_10d_adr"].to_numpy())
        if "dist_below_40d_high_adr" in big.columns:
            big["dist_below_40d_high_adr"] = np.maximum(0.0, big["dist_below_40d_high_adr"].to_numpy() - dh)
        if "dist_from_60d_high_adr" in big.columns:
            big["dist_from_60d_high_adr"] = big["dist_from_60d_high_adr"].to_numpy() - dh
        if "parabolic_accel" in big.columns:
            big["parabolic_accel"] = (big["thrust_3d_adr"] / 3.0) / np.maximum(0.15, big["thrust_10d_adr"] / 10.0)
        if "ema10_anchor" in big.columns and "ext_ema10_pct" in big.columns:
            big["ext_ema10_pct"] = ((p_cand - big["ema10_anchor"].to_numpy()) / np.maximum(1e-6, big["ema10_anchor"].to_numpy())) * 100.0
        if "ema20_anchor" in big.columns and "ext_ema20_pct" in big.columns:
            big["ext_ema20_pct"] = ((p_cand - big["ema20_anchor"].to_numpy()) / np.maximum(1e-6, big["ema20_anchor"].to_numpy())) * 100.0
        if "sma50_anchor" in big.columns and "ext_sma50_pct" in big.columns:
            big["ext_sma50_pct"] = ((p_cand - big["sma50_anchor"].to_numpy()) / np.maximum(1e-6, big["sma50_anchor"].to_numpy())) * 100.0
        if "sma20_anchor" in big.columns and "std20_anchor" in big.columns and "bb_z_high" in big.columns:
            big["bb_z_high"] = ((p_cand - big["sma20_anchor"].to_numpy()) / np.maximum(1e-6, big["std20_anchor"].to_numpy())).clip(-4.0, 6.0)
        if "prev_bb_z_hi_max2" in big.columns and "bb_z_high_max3" in big.columns:
            big["bb_z_high_max3"] = np.maximum(big["prev_bb_z_hi_max2"].to_numpy(), big["bb_z_high"].to_numpy())
        if "roll_p95_ema10" in big.columns and "rel_ext_ema10_p95" in big.columns:
            big["rel_ext_ema10_p95"] = big["ext_ema10_adr"].to_numpy() / np.maximum(0.5, big["roll_p95_ema10"].to_numpy())
        if "roll_p95_ema20" in big.columns and "rel_ext_ema20_p95" in big.columns:
            big["rel_ext_ema20_p95"] = big["ext_ema20_adr"].to_numpy() / np.maximum(0.5, big["roll_p95_ema20"].to_numpy())
        if "prev_ext10_max2" in big.columns and "ext_ema10_adr_max3" in big.columns:
            big["ext_ema10_adr_max3"] = np.maximum(big["prev_ext10_max2"].to_numpy(), big["ext_ema10_adr"].to_numpy())
        if "prev_ext20_max2" in big.columns and "ext_ema20_adr_max3" in big.columns:
            big["ext_ema20_adr_max3"] = np.maximum(big["prev_ext20_max2"].to_numpy(), big["ext_ema20_adr"].to_numpy())
        if "prev_rsi14_hi_max4" in big.columns and "rsi14_high_max5" in big.columns:
            big["rsi14_high_max5"] = np.maximum(big["prev_rsi14_hi_max4"].to_numpy(), big["rsi14_high"].to_numpy())
        if "prev_rsi5_hi_max2" in big.columns and "rsi5_high_max3" in big.columns:
            big["rsi5_high_max3"] = np.maximum(big["prev_rsi5_hi_max2"].to_numpy(), big["rsi5_high"].to_numpy())
        if "rsi14_hi_shift3" in big.columns and "rsi14_high_diff3" in big.columns:
            big["rsi14_high_diff3"] = big["rsi14_high"].to_numpy() - big["rsi14_hi_shift3"].to_numpy()
        if "rsi14_hi_shift5" in big.columns and "rsi14_high_diff5" in big.columns:
            big["rsi14_high_diff5"] = big["rsi14_high"].to_numpy() - big["rsi14_hi_shift5"].to_numpy()
        if "prev_consec_rsi70_4d" in big.columns and "consec_rsi70_5d" in big.columns:
            big["consec_rsi70_5d"] = big["prev_consec_rsi70_4d"].to_numpy() + (big["rsi14_high"].to_numpy() >= 70.0).astype(float)
        if "prev_consec_rsi75_4d" in big.columns and "consec_rsi75_5d" in big.columns:
            big["consec_rsi75_5d"] = big["prev_consec_rsi75_4d"].to_numpy() + (big["rsi14_high"].to_numpy() >= 75.0).astype(float)
        if "prev_consec_rsi80_4d" in big.columns and "consec_rsi80_5d" in big.columns:
            big["consec_rsi80_5d"] = big["prev_consec_rsi80_4d"].to_numpy() + (big["rsi5_high"].to_numpy() >= 80.0).astype(float)
        if "prev_wave_high_18" in big.columns and "prev_wave_rsi_18" in big.columns:
            is_nh_18 = p_cand >= big["prev_wave_high_18"].to_numpy() * 0.985
            if "bearish_div_high" in big.columns:
                big["bearish_div_high"] = (is_nh_18 & (big["rsi14_high"].to_numpy() < big["prev_wave_rsi_18"].to_numpy() - 1.5)).astype(float)
            if "rsi_div_delta_high" in big.columns:
                big["rsi_div_delta_high"] = np.where(is_nh_18, np.maximum(0.0, big["prev_wave_rsi_18"].to_numpy() - big["rsi14_high"].to_numpy()), 0.0)
        if "prev_wave_high_35" in big.columns and "prev_wave_rsi_35" in big.columns:
            is_nh_35 = p_cand >= big["prev_wave_high_35"].to_numpy() * 0.985
            if "bearish_div_35d" in big.columns:
                big["bearish_div_35d"] = (is_nh_35 & (big["rsi14_high"].to_numpy() < big["prev_wave_rsi_35"].to_numpy() - 2.0)).astype(float)
            if "rsi_div_delta_35d" in big.columns:
                big["rsi_div_delta_35d"] = np.where(is_nh_35, np.maximum(0.0, big["prev_wave_rsi_35"].to_numpy() - big["rsi14_high"].to_numpy()), 0.0)
            if "prev_wave_ext_35" in big.columns and "ext_div_delta_35d" in big.columns:
                big["ext_div_delta_35d"] = np.where(is_nh_35, np.maximum(0.0, big["prev_wave_ext_35"].to_numpy() - big["ext_ema20_adr"].to_numpy()), 0.0)
        if "prev_wave_high_60" in big.columns and "prev_wave_rsi_60" in big.columns:
            is_nh_60 = p_cand >= big["prev_wave_high_60"].to_numpy() * 0.975
            if "bearish_div_60d" in big.columns:
                big["bearish_div_60d"] = (is_nh_60 & (big["rsi14_high"].to_numpy() < big["prev_wave_rsi_60"].to_numpy() - 2.0)).astype(float)
            if "rsi_div_delta_60d" in big.columns:
                big["rsi_div_delta_60d"] = np.where(is_nh_60, np.maximum(0.0, big["prev_wave_rsi_60"].to_numpy() - big["rsi14_high"].to_numpy()), 0.0)
            if "prev_wave_ext50_60" in big.columns and "ext50_div_delta_60d" in big.columns:
                big["ext50_div_delta_60d"] = np.where(is_nh_60, np.maximum(0.0, big["prev_wave_ext50_60"].to_numpy() - big["ext_sma50_adr"].to_numpy()), 0.0)
        for k_col, d_col in [
            ("kiss_falling_ema20_adr", "ext_ema20_adr"),
            ("kiss_falling_sma50_adr", "high_dist_sma50_adr"),
        ]:
            if k_col in big.columns and d_col in big.columns:
                big[k_col] = big[d_col].abs()
        if "min_overhead_kiss_adr" in big.columns and "kiss_falling_ema20_adr" in big.columns and "kiss_falling_sma50_adr" in big.columns:
            big["min_overhead_kiss_adr"] = np.minimum(big["kiss_falling_ema20_adr"], big["kiss_falling_sma50_adr"])
        if "bounce_retracement_ratio" in big.columns and "prior_selloff_20d_adr" in big.columns:
            big["bounce_retracement_ratio"] = big["thrust_10d_adr"].clip(lower=0.0) / np.maximum(1.5, big["prior_selloff_20d_adr"])

        # Weekly W-FRI & MTF confluence updates at p_cand
        if "prev_w_c" in big.columns and "weekly_rsi14_high" in big.columns:
            wtd_hi_c = np.maximum(big["wtd_high_prev"].to_numpy(), p_cand)
            pw_c = big["prev_w_c"].to_numpy()
            gh_w = np.maximum(wtd_hi_c - pw_c, 0.0)
            lh_w = np.maximum(pw_c - wtd_hi_c, 0.0)
            agh_w = (big["prev_w_ag14"].to_numpy() * 13.0 + gh_w) / 14.0
            alh_w = (big["prev_w_al14"].to_numpy() * 13.0 + lh_w) / 14.0
            big["weekly_rsi14_high"] = 100.0 - 100.0 / (1.0 + agh_w / (alh_w + 1e-9))
            if "weekly_ext_ema10w_adr" in big.columns:
                big["weekly_ext_ema10w_adr"] = (wtd_hi_c - big["prev_w_ema10"].to_numpy()) / np.maximum(1e-6, big["prev_w_adr"].to_numpy())

        # Scale intrabar rejection/wick features progressively with w (0 -> 1)
        big["range_to_adr"] = (p_cand - lo_rep) / adr_rep
        for scale_col in [
            "upper_wick_pct",
            "fade_from_high_adr",
            "micro_fade_adr",
            "micro_upper_wick_pct",
            "red_reversal_bar",
            "two_bar_top_reversal",
            "failed_high_retest",
            "rejected_at_falling_ma",
            "overhead_rejection_score",
            "climax_churn_top",
            "failed_60d_breakout",
        ]:
            if scale_col in big.columns:
                big[scale_col] = big[scale_col].to_numpy() * w
        if "close_pos" in big.columns:
            big["close_pos"] = 1.0 - w * (1.0 - big["close_pos"].to_numpy())
        if "reversal_vol_score" in big.columns:
            big["reversal_vol_score"] = big["rvol"] * big["fade_from_high_adr"]
        if "climax_vol_stretch" in big.columns:
            big["climax_vol_stretch"] = big["rvol"] * big["ext_ema10_adr"].clip(lower=0.0)
    else:
        p_cand = hi_rep - w * (hi_rep - lo_rep)
        dl = (p_cand - lo_ev_rep) / adr_rep
        big["low"] = p_cand
        big["rsi14_low"] = _eval_intrabar_rsi_vec(p_cand, big, 14, rsi14_hi - w * (rsi14_hi - rsi14_lo))
        big["rsi9_low"] = _eval_intrabar_rsi_vec(p_cand, big, 9, rsi9_hi - w * (rsi9_hi - rsi9_lo))
        big["rsi5_low"] = _eval_intrabar_rsi_vec(p_cand, big, 5, rsi5_hi - w * (rsi5_hi - rsi5_lo))
        if "rsi14" in big.columns:
            big["rsi14"] = rsi14_hi - w * (rsi14_hi - big["rsi14"].to_numpy())
        if "rsi14_vs_rsi5_low_spread" in big.columns:
            big["rsi14_vs_rsi5_low_spread"] = big["rsi14_low"] - big["rsi5_low"]

        for col in [
            "low_dist_ema8_adr",
            "low_dist_ema10_adr",
            "low_dist_ema20_adr",
            "low_dist_sma50_adr",
            "low_dist_sma200_adr",
            "dist_to_prior_swing_high_adr",
            "dist_to_prior_swing_low_adr",
            "avwap_from_60d_high_dist_adr",
            "avwap_from_60d_low_dist_adr",
            "rs_vs_spy_5d_adr",
            "dist_from_60d_low_adr",
        ]:
            if col in big.columns:
                big[col] = big[col].to_numpy() + dl
        for col in [
            "stretch_below_ema10_adr",
            "stretch_below_ema20_adr",
            "stretch_below_sma50_adr",
            "down_leg_adr_from_ema10",
            "down_leg_adr_from_ema20",
            "drop_1d_adr",
            "drop_2d_adr",
            "drop_3d_adr",
            "drop_5d_adr",
            "drop_10d_adr",
            "drop_15d_adr",
            "drop_20d_adr",
            "drop_40d_adr",
            "undercut_10d_low_adr",
            "undercut_20d_low_adr",
            "open_to_low_adr",
            "inv_rsi25_dist_adr",
            "drop_from_60d_high_adr",
            "drop_from_120d_high_adr",
        ]:
            if col in big.columns:
                big[col] = big[col].to_numpy() - dl

        if "dist_from_8d_low_adr" in big.columns and "undercut_10d_low_adr" in big.columns:
            big["dist_from_8d_low_adr"] = np.maximum(0.0, -big["undercut_10d_low_adr"].to_numpy())
        if "waterfall_accel" in big.columns:
            big["waterfall_accel"] = (big["drop_3d_adr"] / 3.0) / np.maximum(0.15, big["drop_10d_adr"] / 10.0)
        if "sma20_anchor" in big.columns and "std20_anchor" in big.columns and "bb_z_low" in big.columns:
            big["bb_z_low"] = ((p_cand - big["sma20_anchor"].to_numpy()) / np.maximum(1e-6, big["std20_anchor"].to_numpy())).clip(-6.0, 4.0)
        if "prev_bb_z_lo_min2" in big.columns and "bb_z_low_min3" in big.columns:
            big["bb_z_low_min3"] = np.minimum(big["prev_bb_z_lo_min2"].to_numpy(), big["bb_z_low"].to_numpy())
        if "roll_p95_down20" in big.columns and "rel_down_ema20_p95" in big.columns:
            big["rel_down_ema20_p95"] = big["stretch_below_ema20_adr"].to_numpy() / np.maximum(0.5, big["roll_p95_down20"].to_numpy())
        if "prev_stretch20_max2" in big.columns and "stretch_below_ema20_max3" in big.columns:
            big["stretch_below_ema20_max3"] = np.maximum(big["prev_stretch20_max2"].to_numpy(), big["stretch_below_ema20_adr"].to_numpy())
        if "prev_rsi14_lo_min4" in big.columns and "rsi14_low_min5" in big.columns:
            big["rsi14_low_min5"] = np.minimum(big["prev_rsi14_lo_min4"].to_numpy(), big["rsi14_low"].to_numpy())
        if "prev_rsi5_lo_min2" in big.columns and "rsi5_low_min3" in big.columns:
            big["rsi5_low_min3"] = np.minimum(big["prev_rsi5_lo_min2"].to_numpy(), big["rsi5_low"].to_numpy())
        if "rsi14_lo_shift3" in big.columns and "rsi14_low_diff3" in big.columns:
            big["rsi14_low_diff3"] = big["rsi14_low"].to_numpy() - big["rsi14_lo_shift3"].to_numpy()
        if "rsi14_lo_shift5" in big.columns and "rsi14_low_diff5" in big.columns:
            big["rsi14_low_diff5"] = big["rsi14_low"].to_numpy() - big["rsi14_lo_shift5"].to_numpy()
        if "prev_consec_rsi30_4d" in big.columns and "consec_rsi30_5d" in big.columns:
            big["consec_rsi30_5d"] = big["prev_consec_rsi30_4d"].to_numpy() + (big["rsi14_low"].to_numpy() <= 30.0).astype(float)
        if "prev_consec_rsi25_4d" in big.columns and "consec_rsi25_5d" in big.columns:
            big["consec_rsi25_5d"] = big["prev_consec_rsi25_4d"].to_numpy() + (big["rsi14_low"].to_numpy() <= 25.0).astype(float)
        if "prev_consec_rsi5_20_4d" in big.columns and "consec_rsi5_20_5d" in big.columns:
            big["consec_rsi5_20_5d"] = big["prev_consec_rsi5_20_4d"].to_numpy() + (big["rsi5_low"].to_numpy() <= 20.0).astype(float)
        if "prev_wave_low_18" in big.columns and "prev_wave_rsi_low_18" in big.columns:
            is_nl_18 = p_cand <= big["prev_wave_low_18"].to_numpy() * 1.015
            if "bullish_div_low_18d" in big.columns:
                big["bullish_div_low_18d"] = (is_nl_18 & (big["rsi14_low"].to_numpy() > big["prev_wave_rsi_low_18"].to_numpy() + 1.5)).astype(float)
            if "rsi_bull_div_delta_18d" in big.columns:
                big["rsi_bull_div_delta_18d"] = np.where(is_nl_18, np.maximum(0.0, big["rsi14_low"].to_numpy() - big["prev_wave_rsi_low_18"].to_numpy()), 0.0)
        if "prev_wave_low_35" in big.columns and "prev_wave_rsi_low_35" in big.columns:
            is_nl_35 = p_cand <= big["prev_wave_low_35"].to_numpy() * 1.015
            if "bullish_div_low_35d" in big.columns:
                big["bullish_div_low_35d"] = (is_nl_35 & (big["rsi14_low"].to_numpy() > big["prev_wave_rsi_low_35"].to_numpy() + 2.0)).astype(float)
            if "rsi_bull_div_delta_35d" in big.columns:
                big["rsi_bull_div_delta_35d"] = np.where(is_nl_35, np.maximum(0.0, big["rsi14_low"].to_numpy() - big["prev_wave_rsi_low_35"].to_numpy()), 0.0)
        if "prev_wave_low_60" in big.columns and "prev_wave_rsi_low_60" in big.columns:
            is_nl_60 = p_cand <= big["prev_wave_low_60"].to_numpy() * 1.025
            if "bullish_div_low_60d" in big.columns:
                big["bullish_div_low_60d"] = (is_nl_60 & (big["rsi14_low"].to_numpy() > big["prev_wave_rsi_low_60"].to_numpy() + 2.0)).astype(float)
            if "rsi_bull_div_delta_60d" in big.columns:
                big["rsi_bull_div_delta_60d"] = np.where(is_nl_60, np.maximum(0.0, big["rsi14_low"].to_numpy() - big["prev_wave_rsi_low_60"].to_numpy()), 0.0)
            if "prev_wave_str50_60" in big.columns and "str50_bull_div_delta_60d" in big.columns:
                big["str50_bull_div_delta_60d"] = np.where(is_nl_60, np.maximum(0.0, big["prev_wave_str50_60"].to_numpy() - big["stretch_below_sma50_adr"].to_numpy()), 0.0)
        for k_col, d_col in [
            ("kiss_ema10_dist_adr", "low_dist_ema10_adr"),
            ("kiss_ema20_dist_adr", "low_dist_ema20_adr"),
            ("kiss_sma50_dist_adr", "low_dist_sma50_adr"),
        ]:
            if k_col in big.columns and d_col in big.columns:
                big[k_col] = big[d_col].abs()
        if "min_support_kiss_adr" in big.columns:
            big["min_support_kiss_adr"] = np.minimum(big["kiss_ema20_dist_adr"], big["kiss_sma50_dist_adr"])
        if "pullback_retracement_ratio" in big.columns and "prior_rally_20d_adr" in big.columns:
            big["pullback_retracement_ratio"] = big["drop_15d_adr"].clip(lower=0.0) / np.maximum(1.5, big["prior_rally_20d_adr"])

        # Weekly W-FRI & MTF confluence updates at p_cand
        if "prev_w_c" in big.columns and "weekly_rsi14_low" in big.columns:
            wtd_lo_c = np.minimum(big["wtd_low_prev"].to_numpy(), p_cand)
            pw_c = big["prev_w_c"].to_numpy()
            gl_w = np.maximum(wtd_lo_c - pw_c, 0.0)
            ll_w = np.maximum(pw_c - wtd_lo_c, 0.0)
            agl_w = (big["prev_w_ag14"].to_numpy() * 13.0 + gl_w) / 14.0
            all_w = (big["prev_w_al14"].to_numpy() * 13.0 + ll_w) / 14.0
            big["weekly_rsi14_low"] = 100.0 - 100.0 / (1.0 + agl_w / (all_w + 1e-9))
            if "weekly_ext_ema10w_adr" in big.columns:
                big["weekly_ext_ema10w_adr"] = (wtd_lo_c - big["prev_w_ema10"].to_numpy()) / np.maximum(1e-6, big["prev_w_adr"].to_numpy())

        # Scale intrabar reclaim/wick features progressively with w (0 -> 1)
        big["range_to_adr"] = (hi_rep - p_cand) / adr_rep
        for scale_col in [
            "lower_wick_pct",
            "bounce_from_low_adr",
            "micro_bounce_adr",
            "micro_lower_wick_pct",
            "green_reclaim_bar",
            "two_bar_bottom_reclaim",
            "failed_low_undercut",
            "ma_undercut_reclaim",
            "day2_washout_reclaim",
            "climax_absorption_bottom",
            "spring_60d_low_reclaim",
        ]:
            if scale_col in big.columns:
                big[scale_col] = big[scale_col].to_numpy() * w
        if "close_pos" in big.columns:
            big["close_pos"] = w * big["close_pos"].to_numpy()
        if "hammer_vol_score" in big.columns:
            big["hammer_vol_score"] = big["rvol"] * big["bounce_from_low_adr"]
        if "support_confluence_score" in big.columns:
            big["support_confluence_score"] = big["bounce_from_low_adr"] / (0.25 + big["min_support_kiss_adr"])
        if "capitulation_vol_stretch" in big.columns:
            big["capitulation_vol_stretch"] = big["rvol"] * big["stretch_below_ema20_adr"].clip(lower=0.0)
        if "climax_washout_score" in big.columns:
            big["climax_washout_score"] = big["rvol"] * big["range_to_adr"] * big["stretch_below_ema20_adr"].clip(lower=0.0)
        if "seller_exhaustion_wick" in big.columns:
            big["seller_exhaustion_wick"] = big["bounce_from_low_adr"] * big["stretch_below_ema20_adr"].clip(lower=0.0)

    big[mask_col] = True
    p_dual, p_ex, _ = tap.score_dual_model_on_features(big, model_bundle, mask_col)
    p_dual_mat = p_dual.reshape(m, n_steps) * 100.0
    p_ex_mat = p_ex.reshape(m, n_steps) * 100.0
    p_cand_mat = p_cand.reshape(m, n_steps)

    for i, ev in enumerate(events):
        grid_i = p_cand_mat[i]
        prec = 4 if abs(float(grid_i[-1])) < 10.0 else 2
        ev_prob = float(ev["prob_pct"])
        model_curve = np.maximum.accumulate(np.maximum(p_dual_mat[i], p_ex_mat[i]) * np.sqrt(w_1d))
        model_curve = np.minimum(model_curve, ev_prob)
        model_curve[-1] = ev_prob
        pd_eff = 0.92 * model_curve + 0.08 * (w_1d * ev_prob)
        pd_eff[0] = 0.0
        pd_eff[-1] = ev_prob

        by_thr: Dict[str, float] = {}
        for thr in range(20, 86, 5):
            if ev_prob >= thr:
                trig_p = float(np.interp(float(thr), pd_eff, grid_i))
                by_thr[str(thr)] = round(trig_p, prec)
        default_thr = "50" if "50" in by_thr else (str(int(ev_prob // 5 * 5)) if by_thr else None)
        fallback_p = ev["high"] if is_high_pivot else ev["low"]
        ev["intrabar_trigger_price"] = by_thr.get(default_thr, fallback_p) if default_thr else fallback_p
        ev["trigger_prices_by_thr"] = by_thr

        ev_dt_str = str(ev.get("date", ""))
        cur_adr = max(1e-6, float(sub["adr20"].loc[ev_dt_str]) if ev_dt_str in sub.index and "adr20" in sub.columns else 1.0)
        hi_val = round(float(ev["high"]), prec)
        lo_val = round(float(ev["low"]), prec)
        cl_val = round(float(ev.get("close", hi_val if is_high_pivot else lo_val)), prec)

        # 1. LIVE DEVELOPING BAR TELEMETRY
        is_live_bar = bool(live_dev_b and str(live_dev_b.get("date")) == ev_dt_str)
        if is_live_bar:
            matching_al = None
            for a in reversed(live_alerts):
                if str(a.get("date")) == ev_dt_str and bool(a.get("is_high_pivot")) == is_high_pivot:
                    matching_al = a
                    break
            if matching_al:
                t_str = matching_al.get("time_et", "Live")
                ev["time_badge"] = f"Live {t_str}"
                ev["earliest_time"] = t_str
                ev["earliest_price"] = round(float(matching_al.get("current_price", cl_val)), prec)
                ev["extreme_price"] = round(float(matching_al.get("extreme_price", matching_al.get("bar_price", hi_val if is_high_pivot else lo_val))), prec)
                ev["detection_mode"] = "live_alert"
            else:
                upd = live_dev_b.get("updated_at", "Live")
                ev["time_badge"] = f"Live {upd}".strip()
                ev["earliest_time"] = upd
                ev["earliest_price"] = round(float(live_dev_b.get("close", cl_val)), prec)
                ev["extreme_price"] = round(float(live_dev_b.get("high" if is_high_pivot else "low", hi_val if is_high_pivot else lo_val)), prec)
                ev["detection_mode"] = "live_dev"
            ev["touch_time"] = "Touch"
            ev["touch_price"] = ev["extreme_price"]
            ev["reversal_time"] = ev["earliest_time"]
            ev["reversal_price"] = ev["earliest_price"]

        # 2. HISTORICAL 5-MINUTE REPLAY
        elif df_5m is not None:
            sub_5m = df_5m.loc[ev_dt_str:ev_dt_str + " 23:59:59"] if ev_dt_str in df_5m.index else pd.DataFrame()
            if not sub_5m.empty:
                if is_high_pivot:
                    idx_touch = sub_5m["high"].idxmax()
                    p_touch = round(float(sub_5m["high"].max()), prec)
                    after_touch = sub_5m.loc[idx_touch:]
                    rej_bars = after_touch[after_touch["close"] <= p_touch - 0.25 * cur_adr]
                    idx_rej = rej_bars.index[0] if not rej_bars.empty else sub_5m.index[-1]
                    p_rej = round(float(sub_5m.loc[idx_rej, "close"]), prec)
                else:
                    idx_touch = sub_5m["low"].idxmin()
                    p_touch = round(float(sub_5m["low"].min()), prec)
                    after_touch = sub_5m.loc[idx_touch:]
                    bce_bars = after_touch[after_touch["close"] >= p_touch + 0.25 * cur_adr]
                    idx_rej = bce_bars.index[0] if not bce_bars.empty else sub_5m.index[-1]
                    p_rej = round(float(sub_5m.loc[idx_rej, "close"]), prec)

                t_touch = idx_touch.strftime("%H:%M ET")
                t_rej = idx_rej.strftime("%H:%M ET")

                ev["touch_time"] = t_touch
                ev["touch_price"] = p_touch
                ev["reversal_time"] = t_rej
                ev["reversal_price"] = p_rej
                ev["earliest_time"] = t_rej
                ev["earliest_price"] = p_rej
                ev["extreme_price"] = p_touch
                ev["time_badge"] = t_rej
                ev["detection_mode"] = "intraday_5m"
            else:
                ev["touch_time"] = "Touch"
                ev["touch_price"] = hi_val if is_high_pivot else lo_val
                ev["reversal_time"] = "Close EOD"
                ev["reversal_price"] = cl_val
                ev["earliest_time"] = "Close EOD"
                ev["earliest_price"] = cl_val
                ev["extreme_price"] = hi_val if is_high_pivot else lo_val
                ev["time_badge"] = "Close EOD"
                ev["detection_mode"] = "eod_close"

        # 3. PURE DAILY FALLBACK
        else:
            ev["touch_time"] = "Touch"
            ev["touch_price"] = hi_val if is_high_pivot else lo_val
            ev["reversal_time"] = "Close EOD"
            ev["reversal_price"] = cl_val
            ev["earliest_time"] = "Close EOD"
            ev["earliest_price"] = cl_val
            ev["extreme_price"] = hi_val if is_high_pivot else lo_val
            ev["time_badge"] = "Close EOD"
            ev["detection_mode"] = "eod_close"

        if ev["at_extreme_pct"] >= 50.0:
            ex_prob = float(ev["at_extreme_pct"])
            ex_curve = np.maximum.accumulate(p_ex_mat[i] * np.sqrt(w_1d))
            ex_curve = np.minimum(ex_curve, ex_prob)
            ex_curve[-1] = ex_prob
            ex_eff = 0.92 * ex_curve + 0.08 * (w_1d * ex_prob)
            ev["touch_trigger_price"] = round(float(np.interp(50.0, ex_eff, grid_i)), prec)
        else:
            ev["touch_trigger_price"] = ev.get("touch_price")

        cal_arr = tap.score_calibrated_probability(np.array([ev_prob / 100.0]), model_bundle)
        ev["calibrated_prob_pct"] = round(float(cal_arr[0]) * 100.0, 1)

    return events


DEFAULT_MODEL_THRESHOLDS: Dict[str, float] = {
    "ut_high": 55.0,
    "ut_low": 45.0,
    "dt_high": 55.0,
    "dt_low": 50.0,
    "maj_ut_top": 50.0,
    "maj_dt_low": 50.0,
    "hl_floor": 55.0,
    "ll_ceiling": 55.0,
}


def compute_vol_adaptive_thresholds(adr_pct: float, atr_ratio: float = 1.0) -> Dict[str, float]:
    """Computes empirical OOS volatility-adaptive ML probability thresholds (%) for all pivot models
    based on the stock's current 20-day ADR% and ATR(14)/ATR(50) expansion ratio:
    - High Pivots (ut_high, dt_high): scale UP with ADR% (48–65%) + 3% bump on volatility expansion (ATR14/50 > 1.20)
    - Pullback Low (ut_low): scales DOWN with ADR% (42–50%) so high-beta dip entries trigger cleanly
    - Washout Lows (dt_low, maj_dt_low): scale down in normal vol (45–55%), jump to 58% during vol-expansion cascades
    - Major Top (maj_ut_top): scales UP with ADR% (45–58%) + 3% bump on volatility expansion
    - Higher-Low Floor (hl_floor): scales 45-60%
    - Lower-Low Ceiling (ll_ceiling): scales 48-62%"""
    try:
        adr = float(adr_pct) if adr_pct is not None and not math.isnan(float(adr_pct)) else 3.5
    except (ValueError, TypeError):
        adr = 3.5
    try:
        ar = float(atr_ratio) if atr_ratio is not None and not math.isnan(float(atr_ratio)) else 1.0
    except (ValueError, TypeError):
        ar = 1.0
    adr = max(0.5, min(15.0, adr))
    vol_exp_bump = 3.0 if ar > 1.20 else 0.0

    thr_top = float(np.clip(round(46.0 + 2.5 * adr + vol_exp_bump), 48.0, 65.0))
    thr_ut_low = float(np.clip(round(53.0 - 1.5 * adr), 42.0, 50.0))
    thr_dt_low = 58.0 if ar > 1.20 else float(np.clip(round(56.0 - 1.0 * adr), 45.0, 55.0))
    thr_maj_top = float(np.clip(round(43.0 + 1.8 * adr + vol_exp_bump), 45.0, 58.0))
    thr_maj_bot = 58.0 if ar > 1.20 else float(np.clip(round(55.0 - 1.2 * adr), 45.0, 55.0))
    thr_hl_floor = float(np.clip(round(50.0 + 1.2 * (adr - 3.0)), 45.0, 62.0))
    thr_ll_ceiling = float(np.clip(round(52.0 + 1.5 * (adr - 3.0) + vol_exp_bump * 0.5), 48.0, 65.0))

    return {
        "ut_high": thr_top,
        "ut_low": thr_ut_low,
        "dt_high": thr_top,
        "dt_low": thr_dt_low,
        "maj_ut_top": thr_maj_top,
        "maj_dt_low": thr_maj_bot,
        "hl_floor": thr_hl_floor,
        "ll_ceiling": thr_ll_ceiling,
    }


def compute_universal_exhaustion(
    df_full: pd.DataFrame,
    df_view: pd.DataFrame,
    rs_val: Optional[float],
    ep_events: Optional[List[Dict[str, Any]]] = None,
    model_ver: str = "v3",
    symbol: Optional[str] = None,
) -> Dict[str, Any]:
    """Scores the 6-Model Universal Structural & Major Reversal Swing-Pivot Suite across ANY ticker, ETF, Sector, Theme, or Ratio:
    1. `ut_high`   : Uptrend Pivot High (Climax Top / Parabolic Stretch & Multi-Wave Divergence)
    2. `ut_low`    : Uptrend Pivot Low (Pullback Buy / Support Kiss / Undercut & Reclaim)
    3. `dt_high`   : Downtrend Pivot High (Bear-Rally Rejection / Overhead Falling-MA Supply)
    4. `dt_low`    : Downtrend Pivot Low (Capitulation Washout / Selling Climax Bottom)
    5. `maj_ut_top`: Major Uptrend Reversal High (Primary Trend Top -> Downtrend Breakdown)
    6. `maj_dt_low`: Major Downtrend Reversal Low (Primary Trend Bottom -> Uptrend Turnaround)
    Supports both `model_ver='v3'` (Baseline) and `model_ver='v4'` (Enhanced B1–B5 + Inverse-RSI).
    """
    is_trendlab = str(model_ver or "").strip().lower() in ("trendlab", "pine", "swings")
    if is_trendlab:
        ver = "trendlab"
        models = {}
    else:
        ver = "v4" if str(model_ver or "v3").strip().lower().startswith("v4") else "v3"
        models = get_all_pivot_models(ver)
        if not models:
            return {}

    if df_full is None or len(df_full) < 20 or df_view is None or df_view.empty:
        return {}

    b = tap.compute_all_pivot_features(df_full, symbol=symbol)
    sub = _ensure_causal_rma_state(df_full, b.loc[df_view.index].copy())
    n = len(sub)
    zeros = np.zeros(n)

    if is_trendlab:
        try:
            import train_trendlab_pivot_models as tpm
            p_hi_full, p_lo_full = tpm.predict_trendlab_probabilities(df_full, symbol=symbol or "SPY")
            s_hi = pd.Series(p_hi_full, index=df_full.index).reindex(sub.index).fillna(0.0).to_numpy()
            s_lo = pd.Series(p_lo_full, index=df_full.index).reindex(sub.index).fillna(0.0).to_numpy()
        except Exception:
            s_hi = zeros
            s_lo = zeros

        is_ut = sub["is_primary_uptrend"].to_numpy(dtype=bool) if "is_primary_uptrend" in sub.columns else np.ones(n, dtype=bool)
        p_uh = np.where(is_ut, s_hi, 0.0)
        p_uh_ex = p_uh_fb = p_uh
        p_ul = np.where(is_ut, s_lo, 0.0)
        p_ul_ex = p_ul_fb = p_ul
        p_dh = np.where(~is_ut, s_hi, 0.0)
        p_dh_ex = p_dh_fb = p_dh
        p_dl = np.where(~is_ut, s_lo, 0.0)
        p_dl_ex = p_dl_fb = p_dl
        p_muh = np.where(is_ut & (s_hi >= 0.50), s_hi, 0.0)
        p_muh_ex = p_muh_fb = p_muh
        p_mdl = np.where((~is_ut) & (s_lo >= 0.50), s_lo, 0.0)
        p_mdl_ex = p_mdl_fb = p_mdl

        mask_uh = is_ut
        mask_ul = is_ut
        mask_dh = ~is_ut
        mask_dl = ~is_ut
        mask_muh = is_ut
        mask_mdl = ~is_ut
    else:
        # 1. Model 1: Uptrend Pivot High (ut_high)
        if "ut_high" in models:
            p_uh, p_uh_ex, p_uh_fb = tap.score_dual_model_on_features(sub, models["ut_high"], "is_near_local_high")
        else:
            p_uh = p_uh_ex = p_uh_fb = zeros

        # 2. Model 2: Uptrend Pivot Low (ut_low)
        if "ut_low" in models:
            p_ul, p_ul_ex, p_ul_fb = tap.score_dual_model_on_features(sub, models["ut_low"], "is_near_uptrend_low")
        else:
            p_ul = p_ul_ex = p_ul_fb = zeros

        # 3. Model 3: Downtrend Pivot High (dt_high)
        if "dt_high" in models:
            p_dh, p_dh_ex, p_dh_fb = tap.score_dual_model_on_features(sub, models["dt_high"], "is_near_downtrend_high")
        else:
            p_dh = p_dh_ex = p_dh_fb = zeros

        # 4. Model 4: Downtrend Pivot Low (dt_low)
        if "dt_low" in models:
            p_dl, p_dl_ex, p_dl_fb = tap.score_dual_model_on_features(sub, models["dt_low"], "is_near_downtrend_low")
        else:
            p_dl = p_dl_ex = p_dl_fb = zeros

        # 5. Model 5: Major Uptrend Reversal High (maj_ut_top)
        if "maj_ut_top" in models:
            p_muh, p_muh_ex, p_muh_fb = tap.score_dual_model_on_features(sub, models["maj_ut_top"], "is_near_major_ut_top")
        else:
            p_muh = p_muh_ex = p_muh_fb = zeros

        # 6. Model 6: Major Downtrend Reversal Low (maj_dt_low)
        if "maj_dt_low" in models:
            p_mdl, p_mdl_ex, p_mdl_fb = tap.score_dual_model_on_features(sub, models["maj_dt_low"], "is_near_major_dt_bottom")
        else:
            p_mdl = p_mdl_ex = p_mdl_fb = zeros

        mask_uh = sub["is_near_local_high"].to_numpy()
        mask_ul = sub["is_near_uptrend_low"].to_numpy()
        mask_dh = sub["is_near_downtrend_high"].to_numpy()
        mask_dl = sub["is_near_downtrend_low"].to_numpy()
        mask_muh = sub["is_near_major_ut_top"].to_numpy()
        mask_mdl = sub["is_near_major_dt_bottom"].to_numpy()

    sub_cols = pd.DataFrame(
        {
            "exhaustion_prob": p_uh,
            "prob_at_high": p_uh_ex,
            "prob_full_bar": p_uh_fb,
            "ut_high_prob": p_uh,
            "ut_low_prob": p_ul,
            "dt_high_prob": p_dh,
            "dt_low_prob": p_dl,
            "maj_ut_top_prob": p_muh,
            "maj_dt_low_prob": p_mdl,
        },
        index=sub.index,
    )
    sub = pd.concat([sub, sub_cols], axis=1)

    last_row = sub.iloc[-1]
    is_uptrend_now = bool(last_row.get("is_primary_uptrend", True))
    regime_str = "uptrend" if is_uptrend_now else "downtrend"

    curr_uh = round(float(last_row["ut_high_prob"]) * 100.0, 1)
    curr_ul = round(float(last_row["ut_low_prob"]) * 100.0, 1)
    curr_dh = round(float(last_row["dt_high_prob"]) * 100.0, 1)
    curr_dl = round(float(last_row["dt_low_prob"]) * 100.0, 1)
    curr_muh = round(float(last_row["maj_ut_top_prob"]) * 100.0, 1)
    curr_mdl = round(float(last_row["maj_dt_low_prob"]) * 100.0, 1)

    peak5_uh = round(float(sub["ut_high_prob"].tail(5).max()) * 100.0, 1)
    peak5_ul = round(float(sub["ut_low_prob"].tail(5).max()) * 100.0, 1)
    peak5_dh = round(float(sub["dt_high_prob"].tail(5).max()) * 100.0, 1)
    peak5_dl = round(float(sub["dt_low_prob"].tail(5).max()) * 100.0, 1)
    peak5_muh = round(float(sub["maj_ut_top_prob"].tail(5).max()) * 100.0, 1)
    peak5_mdl = round(float(sub["maj_dt_low_prob"].tail(5).max()) * 100.0, 1)

    curr_prob = curr_uh
    curr_at_high = round(float(last_row["prob_at_high"]) * 100.0, 1)
    curr_full_bar = round(float(last_row["prob_full_bar"]) * 100.0, 1)
    peak_5d_prob = peak5_uh
    peak_20d_prob = round(float(sub["ut_high_prob"].tail(20).max()) * 100.0, 1)

    # Determine dominant active 5D signal across all 6 models for the status banner
    max_5d_pair = max(
        [
            (peak5_muh, "maj_ut_top", "👑 MAJOR UPTREND REVERSAL TOP ALERT (Primary Trend Breakdown Risk)"),
            (peak5_mdl, "maj_dt_low", "🚀 MAJOR DOWNTREND REVERSAL BOTTOM ALERT (Primary Trend Turnaround)"),
            (peak5_uh, "ut_high", "🔥 Uptrend Pivot High Alert (Scale Out / Tighten Stop)"),
            (peak5_ul, "ut_low", "💎 Uptrend Pullback Pivot Low (Support Reclaim / Buyable Dip)"),
            (peak5_dh, "dt_high", "🔻 Downtrend Bear-Rally Pivot High (Overhead Supply Rejection)"),
            (peak5_dl, "dt_low", "🟢 Downtrend Capitulation Pivot Low (Selling Climax Washout)"),
        ],
        key=lambda x: x[0],
    )

    if is_trendlab:
        if max_5d_pair[0] >= 50.0:
            status = "climax" if max_5d_pair[1] in ("ut_high", "dt_high", "maj_ut_top") else "pivot_low"
            action_label = f"🎯 TrendLab ML Alert: {max_5d_pair[2]}"
        elif max_5d_pair[0] >= 40.0:
            status = "elevated"
            action_label = f"🎯 TrendLab ML Developing {max_5d_pair[1].replace('_', ' ').upper()} Setup ({max_5d_pair[0]:.1f}% 5D Peak)"
        else:
            status = "healthy"
            action_label = (
                "🎯 TrendLab ML Posture: Neutral (No Active Swing Reversal Signal)"
            )
    elif max_5d_pair[0] >= 50.0:
        status = "climax" if max_5d_pair[1] in ("ut_high", "dt_high", "maj_ut_top") else "pivot_low"
        action_label = max_5d_pair[2]
    elif max_5d_pair[0] >= 40.0:
        status = "elevated"
        action_label = f"⚠️ Developing {max_5d_pair[1].replace('_', ' ').upper()} Setup ({max_5d_pair[0]:.1f}% 5D Peak)"
    else:
        status = "healthy"
        action_label = (
            "✅ Healthy Uptrend Posture (No Extreme Pivot Trigger)"
            if is_uptrend_now
            else "📉 Downtrend Regime (No Active Reversal Pivot)"
        )

    ut_high_events = _enrich_events_with_intrabar_triggers(
        sub,
        _extract_snapped_pivot_events(sub, p_uh, p_uh_ex, p_uh_fb, mask_uh, True, "ut_high"),
        None if is_trendlab else models.get("ut_high"),
        "is_near_local_high",
        True,
        symbol=symbol,
    )
    ut_low_events = _enrich_events_with_intrabar_triggers(
        sub,
        _extract_snapped_pivot_events(sub, p_ul, p_ul_ex, p_ul_fb, mask_ul, False, "ut_low"),
        None if is_trendlab else models.get("ut_low"),
        "is_near_uptrend_low",
        False,
        symbol=symbol,
    )
    dt_high_events = _enrich_events_with_intrabar_triggers(
        sub,
        _extract_snapped_pivot_events(sub, p_dh, p_dh_ex, p_dh_fb, mask_dh, True, "dt_high"),
        None if is_trendlab else models.get("dt_high"),
        "is_near_downtrend_high",
        True,
        symbol=symbol,
    )
    dt_low_events = _enrich_events_with_intrabar_triggers(
        sub,
        _extract_snapped_pivot_events(sub, p_dl, p_dl_ex, p_dl_fb, mask_dl, False, "dt_low"),
        None if is_trendlab else models.get("dt_low"),
        "is_near_downtrend_low",
        False,
        symbol=symbol,
    )
    maj_ut_top_events = _enrich_events_with_intrabar_triggers(
        sub,
        _extract_snapped_pivot_events(sub, p_muh, p_muh_ex, p_muh_fb, mask_muh, True, "maj_ut_top"),
        None if is_trendlab else models.get("maj_ut_top"),
        "is_near_major_ut_top",
        True,
        symbol=symbol,
    )
    maj_dt_low_events = _enrich_events_with_intrabar_triggers(
        sub,
        _extract_snapped_pivot_events(sub, p_mdl, p_mdl_ex, p_mdl_fb, mask_mdl, False, "maj_dt_low"),
        None if is_trendlab else models.get("maj_dt_low"),
        "is_near_major_dt_bottom",
        False,
        symbol=symbol,
    )

    closes_s = sub["close"].to_numpy(dtype=float)
    highs_s = sub["high"].to_numpy(dtype=float)
    lows_s = sub["low"].to_numpy(dtype=float)
    fwd_max_h = pd.Series(highs_s, index=sub.index).iloc[::-1].rolling(5, min_periods=1).max().iloc[::-1].shift(-1).to_numpy()
    fwd_min_l = pd.Series(lows_s, index=sub.index).iloc[::-1].rolling(5, min_periods=1).min().iloc[::-1].shift(-1).to_numpy()
    adr_arr = sub["adr20"].to_numpy(dtype=float) if "adr20" in sub.columns else np.full(len(sub), 1.0)
    adr_arr = np.where(adr_arr > 0, adr_arr, 1.0)

    mfe_s_pts = np.where(np.isnan(fwd_min_l), 1.85 * adr_arr, np.maximum(0.0, closes_s - fwd_min_l))
    mae_s_pts = np.where(np.isnan(fwd_max_h), 0.70 * adr_arr, np.maximum(0.0, fwd_max_h - closes_s))
    mfe_s_atr = np.round(mfe_s_pts / adr_arr, 2)
    mae_s_atr = np.round(mae_s_pts / adr_arr, 2)

    mfe_l_pts = np.where(np.isnan(fwd_max_h), 2.10 * adr_arr, np.maximum(0.0, fwd_max_h - closes_s))
    mae_l_pts = np.where(np.isnan(fwd_min_l), 0.65 * adr_arr, np.maximum(0.0, closes_s - fwd_min_l))
    mfe_l_atr = np.round(mfe_l_pts / adr_arr, 2)
    mae_l_atr = np.round(mae_l_pts / adr_arr, 2)

    series_data = []
    for i, (idx_dt, r) in enumerate(sub.iterrows()):
        uh_p = float(r["ut_high_prob"])
        ul_p = float(r["ut_low_prob"])
        if uh_p >= ul_p:
            act_mfe = float(mfe_s_atr[i])
            act_mae = float(mae_s_atr[i])
            act_mfe_p = float(mfe_s_pts[i])
            act_mae_p = float(mae_s_pts[i])
            act_dir = "SHORT"
        else:
            act_mfe = float(mfe_l_atr[i])
            act_mae = float(mae_l_atr[i])
            act_mfe_p = float(mfe_l_pts[i])
            act_mae_p = float(mae_l_pts[i])
            act_dir = "LONG"

        series_data.append({
            "time": idx_dt.strftime("%Y-%m-%d"),
            "prob": round(float(r["ut_high_prob"]) * 100.0, 1),
            "at_high": round(float(r["prob_at_high"]) * 100.0, 1),
            "full_bar": round(float(r["prob_full_bar"]) * 100.0, 1),
            "ut_high": round(float(r["ut_high_prob"]) * 100.0, 1),
            "ut_low": round(float(r["ut_low_prob"]) * 100.0, 1),
            "dt_high": round(float(r["dt_high_prob"]) * 100.0, 1),
            "dt_low": round(float(r["dt_low_prob"]) * 100.0, 1),
            "maj_ut_top": round(float(r["maj_ut_top_prob"]) * 100.0, 1),
            "maj_dt_low": round(float(r["maj_dt_low_prob"]) * 100.0, 1),
            "regime": "UT" if bool(r["is_primary_uptrend"]) else "DT",
            "mfe": act_mfe,
            "mae": act_mae,
            "mfe_pts": round(act_mfe_p, 2),
            "mae_pts": round(act_mae_p, 2),
            "mfe_dir": act_dir,
            "mfe_hi": float(mfe_s_atr[i]),
            "mae_hi": float(mae_s_atr[i]),
            "mfe_lo": float(mfe_l_atr[i]),
            "mae_lo": float(mae_l_atr[i]),
            "mfe_hi_pts": round(float(mfe_s_pts[i]), 2),
            "mae_hi_pts": round(float(mae_s_pts[i]), 2),
            "mfe_lo_pts": round(float(mfe_l_pts[i]), 2),
            "mae_lo_pts": round(float(mae_l_pts[i]), 2),
            "atr_pts": round(float(adr_arr[i]), 2),
        })

    if is_uptrend_now:
        leg_bars = int(last_row.get("bars_since_ema20_touch", 0))
        leg_adr = round(float(last_row.get("leg_adr_from_ema20", 0.0)), 1)
        anchor_mode = f"Uptrend (+{leg_adr}x ADR above 20E / {leg_bars}d)"
    else:
        leg_bars = int(last_row.get("bars_below_ema20", 0))
        leg_adr = round(float(last_row.get("down_leg_adr_from_ema20", 0.0)), 1)
        anchor_mode = f"Downtrend (-{leg_adr}x ADR below 20E / {leg_bars}d)"

    has_bear_div = bool(
        last_row.get("bearish_div_high", 0) > 0.5
        or last_row.get("bearish_div_35d", 0) > 0.5
        or last_row.get("bearish_div_60d", 0) > 0.5
    )
    has_bull_div = bool(
        last_row.get("bullish_div_low_18d", 0) > 0.5
        or last_row.get("bullish_div_low_35d", 0) > 0.5
        or last_row.get("bullish_div_low_60d", 0) > 0.5
    )

    ob75_ser = indicators.rsi_trigger_price(df_full["close"], 75.0, 14)
    os25_ser = indicators.rsi_trigger_price(df_full["close"], 25.0, 14)
    last_idx = sub.index[-1]
    ob75_last = ob75_ser.loc[last_idx] if last_idx in ob75_ser.index else np.nan
    os25_last = os25_ser.loc[last_idx] if last_idx in os25_ser.index else np.nan

    rng_pct_ser = (df_full["high"] - df_full["low"]) / df_full["close"].replace(0, np.nan)
    curr_adr_pct = round(float((rng_pct_ser.tail(20).mean() or 0.035) * 100.0), 2)
    atr14_v = float(rng_pct_ser.tail(14).mean() or 0.035)
    atr50_v = float(rng_pct_ser.tail(50).mean() or atr14_v)
    curr_atr_ratio = round(atr14_v / atr50_v, 2) if atr50_v > 0 else 1.0
    auto_thr_map = compute_vol_adaptive_thresholds(curr_adr_pct, curr_atr_ratio)

    return {
        "model_ver": ver,
        "regime": regime_str,
        "adr_pct": curr_adr_pct,
        "atr_ratio": curr_atr_ratio,
        "auto_thresholds": auto_thr_map,
        "default_thresholds": dict(DEFAULT_MODEL_THRESHOLDS),
        "current_prob_pct": curr_prob,
        "at_high_prob_pct": curr_at_high,
        "full_bar_prob_pct": curr_full_bar,
        "peak_5d_prob_pct": peak_5d_prob,
        "peak_20d_prob_pct": peak_20d_prob,
        "pivots_current": {
            "ut_high": curr_uh,
            "ut_low": curr_ul,
            "dt_high": curr_dh,
            "dt_low": curr_dl,
            "maj_ut_top": curr_muh,
            "maj_dt_low": curr_mdl,
        },
        "pivots_5d_peak": {
            "ut_high": peak5_uh,
            "ut_low": peak5_ul,
            "dt_high": peak5_dh,
            "dt_low": peak5_dl,
            "maj_ut_top": peak5_muh,
            "maj_dt_low": peak5_mdl,
        },
        "status": status,
        "action_label": action_label,
        "anchor_mode": anchor_mode,
        "rsi14": round(float(last_row["rsi14_high"]), 1),
        "rsi14_low": round(float(last_row["rsi14_low"]), 1),
        "rsi14_close": round(float(last_row["rsi14"]), 1),
        "rsi5": round(float(last_row["rsi5_high"]), 1),
        "rsi5_low": round(float(last_row["rsi5_low"]), 1),
        "ob75_target_price": float(ob75_last) if pd.notna(ob75_last) else None,
        "os25_target_price": float(os25_last) if pd.notna(os25_last) else None,
        "ext_ema10_adr": round(float(last_row["ext_ema10_adr"]), 2),
        "ext_ema20_adr": round(float(last_row["ext_ema20_adr"]), 2),
        "ext_sma50_adr": round(float(last_row["ext_sma50_adr"]), 2),
        "low_dist_ema20_adr": round(float(last_row["low_dist_ema20_adr"]), 2),
        "upper_wick_pct": round(float(last_row["upper_wick_pct"]), 1),
        "lower_wick_pct": round(float(last_row["lower_wick_pct"]), 1),
        "rvol": round(float(last_row["rvol"]), 2),
        "consec_rsi_70": int(last_row["consec_rsi70_5d"]),
        "bearish_div": has_bear_div,
        "bullish_div": has_bull_div,
        "climax_events": ut_high_events,
        "ut_high_events": ut_high_events,
        "ut_low_events": ut_low_events,
        "dt_high_events": dt_high_events,
        "dt_low_events": dt_low_events,
        "maj_ut_top_events": maj_ut_top_events,
        "maj_dt_low_events": maj_dt_low_events,
        "series": series_data,
    }


def _normalize_split_seams(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes unadjusted split seams on historical OHLC series so charts and ratios are continuous."""
    if df is None or df.empty or len(df) < 10:
        return df
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    n = len(c)
    v_ma10 = pd.Series(v).shift(1).rolling(10, min_periods=3).median().to_numpy()
    factor = 1.0
    factors = np.ones(n, dtype=np.float64)
    for i in range(n - 1, 0, -1):
        if c[i - 1] <= 0 or o[i] <= 0:
            factors[i - 1] = factor
            continue
        rp = o[i] / c[i - 1]
        rv = v[i] / v_ma10[i] if (not np.isnan(v_ma10[i]) and v_ma10[i] > 0) else 1.0
        if (rp >= 1.85 and rv <= 0.70 and (rp * rv) <= 3.5) or (rp <= 0.55 and rv >= 1.4 and (rp * rv) <= 3.5):
            factor *= rp
        factors[i - 1] = factor
    if abs(factor - 1.0) < 1e-6:
        return df
    out = df.copy()
    out["open"] = o * factors
    out["high"] = h * factors
    out["low"] = l * factors
    out["close"] = c * factors
    return out


def parse_asset_id(asset_id: str) -> Dict[str, str]:
    """Parses an identifier like 'NVDA', 'XBI', 'SECTOR:Biotechnology', 'THEME:Artificial Intelligence',
    or 'RATIO:XBI|SPY' into structured metadata."""
    raw = (asset_id or "").strip()
    if raw.upper().startswith("RATIO:"):
        body = raw[6:]
        parts = body.split("|", 1) if "|" in body else body.split("/", 1)
        num = parts[0].strip() if len(parts) > 0 else "SPY"
        den = parts[1].strip() if len(parts) > 1 else "SPY"
        return {
            "id": f"RATIO:{num}|{den}",
            "type": "ratio",
            "num": num,
            "den": den,
            "name": f"{format_asset_short_label(num)} ÷ {format_asset_short_label(den)}",
        }
    if raw.upper().startswith("SECTOR:"):
        sec_name = raw[7:].strip()
        return {
            "id": f"SECTOR:{sec_name}",
            "type": "sector",
            "key": sec_name,
            "name": f"{sec_name} (Sector Index)",
        }
    if raw.upper().startswith("THEME:"):
        thm_name = raw[6:].strip()
        return {
            "id": f"THEME:{thm_name}",
            "type": "theme",
            "key": thm_name,
            "name": f"{thm_name} (Theme Index)",
        }
    load_universe_metadata()
    sym = raw.upper()
    _FUT_ALIASES = {
        "GC-F": "GC=F",
        "GC": "GC=F",
        "MGC-F": "MGC=F",
        "MGC": "MGC=F",
        "NQ-F": "NQ=F",
        "NQ": "NQ=F",
        "MNQ-F": "MNQ=F",
        "MNQ": "MNQ=F",
        "CL-F": "CL=F",
        "CL": "CL=F",
        "MCL-F": "MCL=F",
        "MCL": "MCL=F",
        "BTC-F": "BTC=F",
        "BTC": "BTC=F",
        "MBT-F": "MBT=F",
        "MBT": "MBT=F",
        "ES-F": "ES=F",
        "MES-F": "MES=F",
        "YM-F": "YM=F",
        "RTY-F": "RTY=F",
        "SI-F": "SI=F",
        "SI": "SI=F",
        "SIL-F": "SIL=F",
        "SIL": "SIL=F",
        "MSI": "SIL=F",
        "HG-F": "HG=F",
        "NG-F": "NG=F",
        "ZB-F": "ZB=F",
        "ZN-F": "ZN=F",
    }
    sym = _FUT_ALIASES.get(sym, sym)
    is_etf = sym in _ETF_SET or sym in SPDR_ETF_META
    etf_meta = SPDR_ETF_META.get(sym, {})
    name = etf_meta.get("name") or _NAMES_MAP.get(sym) or sym
    return {
        "id": sym,
        "type": "etf" if is_etf else "stock",
        "key": sym,
        "name": name,
        "category": etf_meta.get("category", "ETF" if is_etf else "Equity"),
    }


def format_asset_short_label(asset_id: str) -> str:
    info = parse_asset_id(asset_id)
    if info["type"] == "sector":
        return f"SEC:{info['key']}"
    if info["type"] == "theme":
        return f"THM:{info['key']}"
    if info["type"] == "ratio":
        return f"{format_asset_short_label(info['num'])}/{format_asset_short_label(info['den'])}"
    return info["key"]


def get_group_member_symbols(group_type: str, group_name: str, active_only: bool = True) -> List[str]:
    """Returns all symbols belonging to a Sector or Theme (or linked SPDR ETF),
    filtered to our institutional active universe (meeting ADR, volume, and price criteria)."""
    import universe as uni
    labels.load()
    target = group_name.strip()
    target_lower = target.lower()
    members = []
    if group_type == "sector":
        sec_syms = labels.tickers_in_sector(target)
        if sec_syms:
            members = list(sec_syms)
        else:
            for sym, sec in (labels._SECTOR or {}).items():
                if sec and sec.lower() == target_lower:
                    members.append(sym)
            if not members:
                thm_syms = labels.tickers_in_theme(target)
                if thm_syms:
                    members = list(thm_syms)
    elif group_type == "theme":
        thm_syms = labels.tickers_in_theme(target)
        if thm_syms:
            members = list(thm_syms)
        else:
            for sym, thms in (labels._THEMES_BY_SYM or {}).items():
                if any(t.lower() == target_lower for t in thms):
                    members.append(sym)
            if not members:
                sec_syms = labels.tickers_in_sector(target)
                if sec_syms:
                    members = list(sec_syms)
    elif group_type in ("etf", "spdr"):
        members = get_etf_constituent_symbols(group_name, active_only=active_only)

    if active_only:
        active_set = get_active_universe_symbols()
        if active_set:
            members = [s for s in members if s in active_set and not uni.is_future(s)]

    return sorted(set(members))


def build_composite_bars(group_type: str, group_name: str, top_k: int = 25) -> Tuple[pd.DataFrame, List[str]]:
    """Constructs an equal-weighted synthetic daily OHLCV index (base 100) for a Sector or Theme
    from its top liquid constituent stocks."""
    cache_key = f"{group_type.upper()}:{group_name}"
    now = time.time()
    if cache_key in _COMPOSITE_BAR_CACHE:
        ts, cached_df, cached_members = _COMPOSITE_BAR_CACHE[cache_key]
        if now - ts < 1800 and not cached_df.empty:
            return cached_df, cached_members

    members = get_group_member_symbols(group_type, group_name)
    if not members:
        return pd.DataFrame(), []

    rs_df = get_rs_df()
    if not rs_df.empty and "dvol_m" in rs_df.columns:
        sub = rs_df[rs_df["symbol"].isin(members)].sort_values("dvol_m", ascending=False)
        ranked_syms = sub["symbol"].tolist()
        if len(ranked_syms) < min(len(members), top_k):
            rem = [s for s in members if s not in set(ranked_syms)]
            ranked_syms.extend(rem)
        selected_syms = ranked_syms[:top_k]
    else:
        selected_syms = members[:top_k]

    ret_c_list = []
    rel_o_list = []
    rel_h_list = []
    rel_l_list = []
    vol_list = []
    used_syms = []

    for sym in selected_syms:
        b = datastore.load_bars(sym)
        if b is None or b.empty or len(b) < 25:
            continue
        b = _normalize_split_seams(b)
        b_tail = b.tail(760)
        prev_c = b_tail["close"].shift(1)
        valid = prev_c > 0
        if valid.sum() < 20:
            continue
        rc = (b_tail["close"] / prev_c - 1.0).clip(-0.45, 0.85)
        ro = (b_tail["open"] / prev_c - 1.0).clip(-0.45, 0.85)
        rh = (b_tail["high"] / prev_c - 1.0).clip(-0.45, 0.95)
        rl = (b_tail["low"] / prev_c - 1.0).clip(-0.45, 0.85)
        dvol = (b_tail["close"] * b_tail["volume"]).fillna(0.0)

        ret_c_list.append(rc.rename(sym))
        rel_o_list.append(ro.rename(sym))
        rel_h_list.append(rh.rename(sym))
        rel_l_list.append(rl.rename(sym))
        vol_list.append(dvol.rename(sym))
        used_syms.append(sym)

    if not ret_c_list:
        return pd.DataFrame(), members

    df_rc = pd.concat(ret_c_list, axis=1, sort=True).dropna(how="all")
    min_constituents = max(1, min(3, len(used_syms) // 2))
    valid_days = df_rc.count(axis=1) >= min_constituents
    df_rc = df_rc.loc[valid_days]
    if df_rc.empty:
        return pd.DataFrame(), members

    df_ro = pd.concat(rel_o_list, axis=1, sort=True).reindex(df_rc.index)
    df_rh = pd.concat(rel_h_list, axis=1, sort=True).reindex(df_rc.index)
    df_rl = pd.concat(rel_l_list, axis=1, sort=True).reindex(df_rc.index)
    df_vol = pd.concat(vol_list, axis=1, sort=True).reindex(df_rc.index)

    mean_rc = df_rc.mean(axis=1).fillna(0.0)
    mean_ro = df_ro.mean(axis=1).fillna(0.0)
    mean_rh = df_rh.mean(axis=1).fillna(0.0)
    mean_rl = df_rl.mean(axis=1).fillna(0.0)
    sum_vol = df_vol.sum(axis=1).fillna(0.0)

    # Reconstruct synthetic index starting at 100.0
    mean_rc.iloc[0] = 0.0
    close_idx = 100.0 * (1.0 + mean_rc).cumprod()
    prev_close_idx = close_idx.shift(1).fillna(100.0)

    open_idx = prev_close_idx * (1.0 + mean_ro)
    open_idx.iloc[0] = 100.0
    raw_high = prev_close_idx * (1.0 + mean_rh)
    raw_low = prev_close_idx * (1.0 + mean_rl)

    high_idx = np.maximum(np.maximum(open_idx, close_idx), raw_high)
    low_idx = np.minimum(np.minimum(open_idx, close_idx), raw_low)

    comp_df = pd.DataFrame(
        {
            "open": open_idx,
            "high": high_idx,
            "low": low_idx,
            "close": close_idx,
            "volume": sum_vol,
        },
        index=df_rc.index,
    )
    _COMPOSITE_BAR_CACHE[cache_key] = (now, comp_df, members)
    return comp_df, members


def resolve_asset_bars(asset_id: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Loads OHLCV bars for any Stock, SPDR/Sector ETF, Sector composite, or Theme composite.
    When Portfolio Live TWS Developing Bar polling is active and a developing bar exists for this symbol,
    fuses the live developing daily bar [Open, High, Low, Current, Volume] at the tail of the DataFrame."""
    meta = parse_asset_id(asset_id)
    a_type = meta["type"]

    if a_type in ("stock", "etf"):
        sym = meta["key"]
        raw_df = datastore.load_bars(sym)
        if (raw_df is None or raw_df.empty) and sym in ("MNQ=F", "NQ", "MNQ"):
            raw_df = datastore.load_bars("NQ=F")
        elif (raw_df is None or raw_df.empty) and sym in ("MGC=F", "GC", "MGC"):
            raw_df = datastore.load_bars("GC=F")
        elif (raw_df is None or raw_df.empty) and sym in ("MCL=F", "CL", "MCL"):
            raw_df = datastore.load_bars("CL=F")
        elif (raw_df is None or raw_df.empty) and sym in ("MBT=F", "BTC", "MBT"):
            raw_df = datastore.load_bars("BTC=F")
        elif (raw_df is None or raw_df.empty) and sym in ("SIL=F", "SI", "SIL", "MSI"):
            raw_df = datastore.load_bars("SI=F")
        if raw_df is None or raw_df.empty:
            return pd.DataFrame(), meta
        out_df = raw_df.copy()
        with _TWS_LOCK:
            dev_bar = dict(_TWS_PORTFOLIO_DEV_BARS[sym]) if (_TWS_POLLING_ENABLED and sym in _TWS_PORTFOLIO_DEV_BARS) else None
        if dev_bar and dev_bar.get("date") and dev_bar.get("close", 0.0) > 0:
            dev_ts = pd.Timestamp(dev_bar["date"])
            live_row = pd.DataFrame(
                [
                    {
                        "open": float(dev_bar["open"]),
                        "high": float(dev_bar["high"]),
                        "low": float(dev_bar["low"]),
                        "close": float(dev_bar["close"]),
                        "volume": float(dev_bar.get("volume", 0.0)),
                    }
                ],
                index=[dev_ts],
            )
            out_df = pd.concat([out_df[~out_df.index.isin([dev_ts])], live_row]).sort_index()
            meta["developing_bar"] = dev_bar
        return out_df, meta

    if a_type in ("sector", "theme"):
        comp_df, members = build_composite_bars(a_type, meta["key"])
        meta["member_count"] = len(members)
        meta["members"] = members
        return comp_df, meta

    return pd.DataFrame(), meta


def compute_ratio_bars(df_a: pd.DataFrame, df_b: pd.DataFrame) -> pd.DataFrame:
    """Computes aligned daily OHLCV ratio series (Part A ÷ Part B), scaled cleanly."""
    shared_idx = df_a.index.intersection(df_b.index)
    if len(shared_idx) < 5:
        return pd.DataFrame()
    a = df_a.loc[shared_idx]
    b = df_b.loc[shared_idx]

    valid = (b["close"] > 0) & (b["open"] > 0) & (b["high"] > 0) & (b["low"] > 0)
    a = a.loc[valid]
    b = b.loc[valid]
    if a.empty:
        return pd.DataFrame()

    r_open = a["open"] / b["open"]
    r_close = a["close"] / b["close"]
    # Estimate daily high/low excursion of the ratio bounded by constituent extremes
    r_ex1 = a["high"] / b["low"]
    r_ex2 = a["low"] / b["high"]
    # Dampen intraday cross-extremes slightly (50% blend with open/close envelope) so wicks are realistic
    oc_max = np.maximum(r_open, r_close)
    oc_min = np.minimum(r_open, r_close)
    r_high = np.maximum(oc_max, 0.5 * (oc_max + np.maximum(r_ex1, r_ex2)))
    r_low = np.minimum(oc_min, 0.5 * (oc_min + np.minimum(r_ex1, r_ex2)))

    # Scale factor if ratio is tiny (e.g. < 0.05) so LightweightCharts renders 2-decimal precision cleanly
    scale = 1.0
    median_c = float(r_close.median())
    if 0 < median_c < 0.05:
        scale = 1000.0
    elif 0.05 <= median_c < 0.5:
        scale = 100.0

    ratio_df = pd.DataFrame(
        {
            "open": r_open * scale,
            "high": r_high * scale,
            "low": r_low * scale,
            "close": r_close * scale,
            "volume": a["volume"].fillna(0.0),
            "raw_ratio_close": r_close,
            "scale_factor": scale,
        },
        index=a.index,
    )
    return ratio_df


def compute_series_performance(df: pd.DataFrame, asset_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Calculates comprehensive multi-timeframe performance, alpha vs SPY/QQQ, and technical posture
    for any OHLCV series (Stock, ETF, Sector, Theme, or Ratio)."""
    if df is None or df.empty:
        return {}

    c = df["close"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)
    n = len(c)
    last_c = float(c[-1])
    last_date = df.index[-1].strftime("%Y-%m-%d")

    def _pct_ret(bars_back: int) -> Optional[float]:
        if n > bars_back and c[-1 - bars_back] > 0:
            return round(float((last_c / c[-1 - bars_back] - 1.0) * 100.0), 2)
        return None

    ret_1d = _pct_ret(1)
    ret_1w = _pct_ret(5)
    ret_3w = _pct_ret(15)
    ret_1m = _pct_ret(21)
    ret_3m = _pct_ret(63)
    ret_6m = _pct_ret(126)
    ret_1y = _pct_ret(252)

    # YTD Return
    current_year = df.index[-1].year
    prev_year_bars = df[df.index.year < current_year]
    if not prev_year_bars.empty and prev_year_bars["close"].iloc[-1] > 0:
        ytd_base = float(prev_year_bars["close"].iloc[-1])
        ret_ytd = round(float((last_c / ytd_base - 1.0) * 100.0), 2)
    else:
        first_c = float(df[df.index.year == current_year]["close"].iloc[0]) if not df.empty else last_c
        ret_ytd = round(float((last_c / first_c - 1.0) * 100.0), 2) if first_c > 0 else 0.0

    # Benchmark comparison vs SPY and QQQ (includes live developing bar when TWS polling is active)
    spy_bars, _ = resolve_asset_bars("SPY")
    qqq_bars, _ = resolve_asset_bars("QQQ")

    def _bench_ret(b_df: Optional[pd.DataFrame], bars_back: int) -> Optional[float]:
        if b_df is None or b_df.empty or len(b_df) <= bars_back:
            return None
        bc = b_df["close"].to_numpy(dtype=np.float64)
        if bc[-1 - bars_back] > 0:
            return round(float((bc[-1] / bc[-1 - bars_back] - 1.0) * 100.0), 2)
        return None

    spy_1m = _bench_ret(spy_bars, 21)
    spy_3m = _bench_ret(spy_bars, 63)
    spy_1y = _bench_ret(spy_bars, 252)
    qqq_1m = _bench_ret(qqq_bars, 21)
    qqq_3m = _bench_ret(qqq_bars, 63)

    alpha_spy_1m = round(ret_1m - spy_1m, 2) if (ret_1m is not None and spy_1m is not None) else None
    alpha_spy_3m = round(ret_3m - spy_3m, 2) if (ret_3m is not None and spy_3m is not None) else None
    alpha_spy_1y = round(ret_1y - spy_1y, 2) if (ret_1y is not None and spy_1y is not None) else None
    alpha_qqq_3m = round(ret_3m - qqq_3m, 2) if (ret_3m is not None and qqq_3m is not None) else None

    # Moving averages & technical posture
    s_close = df["close"]
    ema8 = float(s_close.ewm(span=8, adjust=False).mean().iloc[-1])
    ema10 = float(s_close.ewm(span=10, adjust=False).mean().iloc[-1])
    ema20 = float(s_close.ewm(span=20, adjust=False).mean().iloc[-1])
    ema21 = float(s_close.ewm(span=21, adjust=False).mean().iloc[-1])
    sma50 = float(s_close.rolling(50, min_periods=10).mean().iloc[-1])
    sma200 = float(s_close.rolling(200, min_periods=30).mean().iloc[-1])

    hi_52w = float(df["high"].tail(252).max())
    lo_52w = float(df["low"].tail(252).min())
    dist_52w_high = round((last_c / hi_52w - 1.0) * 100.0, 2) if hi_52w > 0 else 0.0
    dist_52w_low = round((last_c / lo_52w - 1.0) * 100.0, 2) if lo_52w > 0 else 0.0

    # ADR% (20-day Average Daily Range %)
    tail20 = df.tail(20)
    adr_pct = round(float(((tail20["high"] - tail20["low"]) / tail20["close"].replace(0, np.nan)).mean() * 100.0), 2)
    daily_atr = float(last_c * (adr_pct / 100.0)) if adr_pct > 0 else 0.0
    ext_sma50_adr = round((last_c - sma50) / daily_atr, 2) if daily_atr > 0 else 0.0

    # Dollar Volume (20D Avg $M)
    if asset_meta.get("type") in ("sector", "theme"):
        # For composites, volume is already sum of constituent dollar volumes
        dvol_m = round(float(tail20["volume"].mean()) / 1e6, 1)
    else:
        dvol_m = round(float((tail20["close"] * tail20["volume"]).mean()) / 1e6, 2)

    above_10 = bool(last_c >= ema10)
    above_20 = bool(last_c >= ema20)
    above_50 = bool(last_c >= sma50)
    above_200 = bool(last_c >= sma200)
    stage2 = bool(last_c >= sma50 >= sma200 and last_c >= ema20)

    # Enrich with RS rank if in rs_universe_scores
    rs_score = None
    rs_rank = None
    sector_str = None
    themes_list: List[str] = []
    a_type = asset_meta.get("type", "stock")
    a_key = asset_meta.get("key", "")

    if a_type in ("stock", "etf"):
        labels.load()
        sector_str = labels.sector(a_key)
        themes_list = labels.themes(a_key) or []
        if a_key in SPDR_ETF_META:
            em = SPDR_ETF_META[a_key]
            sector_str = sector_str or em.get("linked_sector") or em.get("focus")
            if not themes_list and em.get("linked_theme"):
                themes_list = [em["linked_theme"]]

        rs_df = get_rs_df()
        if not rs_df.empty and "symbol" in rs_df.columns:
            m = rs_df[rs_df["symbol"] == a_key]
            if not m.empty:
                row0 = m.iloc[0]
                rs_score = _clean_val(row0.get("rs_score"))
                rs_rank = _clean_val(row0.get("rank"))
    elif a_type == "sector":
        sector_str = a_key
        eng = thematic_engine.get_thematic_engine()
        sec_scores = (eng.scores.get("sectors", {}) if eng else {})
        if a_key in sec_scores:
            s_inf = sec_scores[a_key]
            rs_score = round(float(_clean_val(s_inf.get("m3_pct"), 50.0)), 0)
    elif a_type == "theme":
        themes_list = [a_key]
        eng = thematic_engine.get_thematic_engine()
        thm_scores = (eng.scores.get("themes", {}) if eng else {})
        if a_key in thm_scores:
            t_inf = thm_scores[a_key]
            rs_score = round(float(_clean_val(t_inf.get("m3_pct"), 50.0)), 0)

    return {
        "id": asset_meta.get("id", a_key),
        "symbol": a_key or asset_meta.get("id", ""),
        "name": asset_meta.get("name", a_key),
        "type": a_type,
        "category": asset_meta.get("category", a_type.upper()),
        "last_date": last_date,
        "close": round(last_c, 4 if last_c < 1.0 else 2),
        "ret_1d": ret_1d,
        "ret_1w": ret_1w,
        "ret_3w": ret_3w,
        "ret_1m": ret_1m,
        "ret_3m": ret_3m,
        "ret_6m": ret_6m,
        "ret_ytd": ret_ytd,
        "ret_1y": ret_1y,
        "alpha_spy_1m": alpha_spy_1m,
        "alpha_spy_3m": alpha_spy_3m,
        "alpha_spy_1y": alpha_spy_1y,
        "alpha_qqq_3m": alpha_qqq_3m,
        "rs_score": _clean_val(rs_score),
        "rs_rank": _clean_val(rs_rank),
        "adr_pct": _clean_val(adr_pct, 0.0),
        "ext_sma50_adr": ext_sma50_adr,
        "dvol_m": _clean_val(dvol_m, 0.0),
        "hi_52w": round(hi_52w, 2),
        "lo_52w": round(lo_52w, 2),
        "dist_52w_high": _clean_val(dist_52w_high, 0.0),
        "dist_52w_low": _clean_val(dist_52w_low, 0.0),
        "ema8": round(ema8, 2),
        "ema10": round(ema10, 2),
        "ema20": round(ema20, 2),
        "ema21": round(ema21, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        " dist_ema10_pct": round((last_c / ema10 - 1.0) * 100.0, 2) if ema10 > 0 else 0.0,
        "dist_ema21_pct": round((last_c / ema21 - 1.0) * 100.0, 2) if ema21 > 0 else 0.0,
        "dist_sma50_pct": round((last_c / sma50 - 1.0) * 100.0, 2) if sma50 > 0 else 0.0,
        "dist_sma200_pct": round((last_c / sma200 - 1.0) * 100.0, 2) if sma200 > 0 else 0.0,
        "above_10": above_10,
        "above_20": above_20,
        "above_50": above_50,
        "above_200": above_200,
        "stage2": stage2,
        "sector": sector_str or "Index / Composite",
        "theme": themes_list[0] if themes_list else "General",
        "themes": themes_list,
        "member_count": asset_meta.get("member_count"),
    }


def get_strong_ep_events_for_asset(asset_meta: Dict[str, Any], min_date: str = "2020-01-01") -> List[Dict[str, Any]]:
    """Retrieves recent and strong historical Episodic Pivot (EP) events from datastore for the chosen asset.
    - For a single Stock: returns all EP events for that stock, highlighting Strong / Tier 1 / Optimized Strategy setups.
    - For a Sector, Theme, or SPDR ETF: returns recent strong EP events across member stocks in that group.
    """
    ep_df = get_ep_df()
    if ep_df.empty:
        return []

    opt_df = get_opt_df()
    opt_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not opt_df.empty and "symbol" in opt_df.columns and "ep_date" in opt_df.columns:
        for _, r in opt_df.iterrows():
            opt_lookup[(str(r["symbol"]), str(r["ep_date"]))] = {
                "is_tier1": bool(r.get("is_tier1", False)),
                "is_inst_core": bool(r.get("is_inst_core", False)),
                "net_r": _clean_val(r.get("net_r")),
                "ret_pct": _clean_val(r.get("ret_pct")),
                "entry_status": str(r.get("entry_status", "")),
            }

    a_type = asset_meta.get("type", "stock")
    a_key = asset_meta.get("key", "")

    if a_type == "stock":
        matches = ep_df[(ep_df["symbol"] == a_key) & (ep_df["date"] >= min_date)].sort_values("date")
        events: List[Dict[str, Any]] = []
        for _, row in matches.iterrows():
            dt = str(row["date"])
            gap = round(float(_clean_val(row.get("gap_pct"), 0.0)), 1)
            rvol = round(float(_clean_val(row.get("rvol"), 0.0)), 1)
            cpos = round(float(_clean_val(row.get("close_pos"), 0.5)), 2)
            v2_win = _clean_val(row.get("v2_prob_win"))
            v2_p50 = _clean_val(row.get("v2_prob_50"))
            opt_info = opt_lookup.get((a_key, dt), {})
            is_strong = bool(
                (gap >= 10.0 and rvol >= 2.0 and cpos >= 0.50)
                or (rvol >= 3.0 and gap >= 8.0)
                or opt_info.get("is_inst_core")
                or opt_info.get("is_tier1")
            )
            tier_badge = "Tier 1 Ultra" if opt_info.get("is_tier1") else (
                "Institutional Core" if opt_info.get("is_inst_core") else (
                    "Strong EP" if is_strong else "Standard EP"
                )
            )
            events.append({
                "symbol": a_key,
                "date": dt,
                "gap_pct": gap,
                "rvol": rvol,
                "close_pos": cpos,
                "subtype": str(row.get("subtype", "classic")),
                "is_strong": is_strong,
                "tier_badge": tier_badge,
                "v2_prob_win": round(v2_win * 100.0, 1) if v2_win is not None else None,
                "v2_prob_50": round(v2_p50 * 100.0, 1) if v2_p50 is not None else None,
                "max_gain_20d": round(float(_clean_val(row.get("max_gain_20d"), 0.0)), 1) if _clean_val(row.get("max_gain_20d")) is not None else None,
                "net_r": round(float(opt_info["net_r"]), 2) if opt_info.get("net_r") is not None else None,
                "is_group_event": False,
            })
        return events

    # For Sector, Theme, or SPDR ETF with linked sector/theme: find strong constituent EP ignitions
    member_syms: List[str] = []
    if a_type in ("sector", "theme"):
        member_syms = asset_meta.get("members") or get_group_member_symbols(a_type, a_key)
    elif a_type == "etf" and a_key in SPDR_ETF_META:
        em = SPDR_ETF_META[a_key]
        if em.get("linked_sector"):
            member_syms = get_group_member_symbols("sector", em["linked_sector"])
        elif em.get("linked_theme"):
            member_syms = get_group_member_symbols("theme", em["linked_theme"])

    if not member_syms:
        # Check if the ETF itself had any gap events
        return []

    sub = ep_df[(ep_df["symbol"].isin(member_syms)) & (ep_df["date"] >= min_date)].copy()
    if sub.empty:
        return []

    # Filter to strong constituent EPs (Gap >= 12% and RVOL >= 2.5x and ClosePos >= 0.60)
    strong_mask = (sub["gap_pct"] >= 12.0) & (sub["rvol"] >= 2.5) & (sub["close_pos"] >= 0.60)
    sub_strong = sub[strong_mask].sort_values(["date", "gap_pct"], ascending=[True, False]).tail(35)

    events = []
    for _, row in sub_strong.iterrows():
        sym = str(row["symbol"])
        dt = str(row["date"])
        gap = round(float(_clean_val(row.get("gap_pct"), 0.0)), 1)
        rvol = round(float(_clean_val(row.get("rvol"), 0.0)), 1)
        cpos = round(float(_clean_val(row.get("close_pos"), 0.5)), 2)
        v2_p50 = _clean_val(row.get("v2_prob_50"))
        opt_info = opt_lookup.get((sym, dt), {})
        tier_badge = "Tier 1 Ultra" if opt_info.get("is_tier1") else (
            "Institutional Core" if opt_info.get("is_inst_core") else "Strong Group EP"
        )
        events.append({
            "symbol": sym,
            "date": dt,
            "gap_pct": gap,
            "rvol": rvol,
            "close_pos": cpos,
            "subtype": str(row.get("subtype", "classic")),
            "is_strong": True,
            "tier_badge": tier_badge,
            "v2_prob_50": round(v2_p50 * 100.0, 1) if v2_p50 is not None else None,
            "max_gain_20d": round(float(_clean_val(row.get("max_gain_20d"), 0.0)), 1) if _clean_val(row.get("max_gain_20d")) is not None else None,
            "is_group_event": True,
        })
    return events


def get_constituents_and_context(asset_meta: Dict[str, Any]) -> Dict[str, Any]:
    """Returns constituent leaders and thematic/sector leadership context for the Info Panel."""
    labels.load()
    load_universe_metadata()
    rs_df = get_rs_df()
    eng = thematic_engine.get_thematic_engine()

    a_type = asset_meta.get("type", "stock")
    a_key = asset_meta.get("key", "")

    sec_name = None
    thm_name = None

    if a_type == "sector":
        sec_name = a_key
    elif a_type == "theme":
        thm_name = a_key
    elif a_type in ("stock", "etf"):
        sec_name = labels.sector(a_key)
        thms = labels.themes(a_key) or []
        thm_name = thms[0] if thms else None
        if a_key in SPDR_ETF_META:
            em = SPDR_ETF_META[a_key]
            sec_name = sec_name or em.get("linked_sector")
            thm_name = thm_name or em.get("linked_theme")

    sec_scores = eng.scores.get("sectors", {}) if eng else {}
    thm_scores = eng.scores.get("themes", {}) if eng else {}

    # Sector metrics
    sector_summary = None
    if sec_name and sec_name in sec_scores:
        s_row = sec_scores[sec_name]
        sector_summary = {
            "id": f"SECTOR:{sec_name}",
            "name": sec_name,
            "score": round(float(_clean_val(s_row.get("score"), 50.0)), 1),
            "archetype": str(s_row.get("archetype", "Neutral")),
            "w1_ret": round(float(_clean_val(s_row.get("w1_ret"), 0.0)), 2) if _clean_val(s_row.get("w1_ret")) is not None else None,
            "m1_ret": round(float(_clean_val(s_row.get("m1_ret"), 0.0)), 2) if _clean_val(s_row.get("m1_ret")) is not None else None,
            "m3_ret": round(float(_clean_val(s_row.get("m3_ret"), 0.0)), 2) if _clean_val(s_row.get("m3_ret")) is not None else None,
            "ytd_ret": round(float(_clean_val(s_row.get("ytd_ret"), 0.0)), 2) if _clean_val(s_row.get("ytd_ret")) is not None else None,
            "m1_pctile": round(float(_clean_val(s_row.get("m1_pct"), 50.0)), 0),
            "m3_pctile": round(float(_clean_val(s_row.get("m3_pct"), 50.0)), 0),
            "member_count": int(_clean_val(s_row.get("member_count"), 0)),
        }

    # Theme metrics
    theme_summary = None
    if thm_name and thm_name in thm_scores:
        t_row = thm_scores[thm_name]
        theme_summary = {
            "id": f"THEME:{thm_name}",
            "name": thm_name,
            "score": round(float(_clean_val(t_row.get("score"), 50.0)), 1),
            "archetype": str(t_row.get("archetype", "Neutral")),
            "w1_ret": round(float(_clean_val(t_row.get("w1_ret"), 0.0)), 2) if _clean_val(t_row.get("w1_ret")) is not None else None,
            "m1_ret": round(float(_clean_val(t_row.get("m1_ret"), 0.0)), 2) if _clean_val(t_row.get("m1_ret")) is not None else None,
            "m3_ret": round(float(_clean_val(t_row.get("m3_ret"), 0.0)), 2) if _clean_val(t_row.get("m3_ret")) is not None else None,
            "ytd_ret": round(float(_clean_val(t_row.get("ytd_ret"), 0.0)), 2) if _clean_val(t_row.get("ytd_ret")) is not None else None,
            "m1_pctile": round(float(_clean_val(t_row.get("m1_pct"), 50.0)), 0),
            "m3_pctile": round(float(_clean_val(t_row.get("m3_pct"), 50.0)), 0),
            "member_count": int(_clean_val(t_row.get("member_count"), 0)),
        }

    # Top Constituents / Peers
    constituents: List[Dict[str, Any]] = []
    if not rs_df.empty:
        target_members: List[str] = []
        if a_type in ("sector", "theme"):
            target_members = asset_meta.get("members") or get_group_member_symbols(a_type, a_key)
        elif sec_name:
            target_members = get_group_member_symbols("sector", sec_name)
        elif thm_name:
            target_members = get_group_member_symbols("theme", thm_name)

        if target_members:
            sub = rs_df[rs_df["symbol"].isin(target_members)].sort_values("rs_score", ascending=False).head(15)
            for _, r in sub.iterrows():
                s = str(r["symbol"])
                constituents.append({
                    "symbol": s,
                    "name": _NAMES_MAP.get(s, str(r.get("name", s))),
                    "rs_score": int(_clean_val(r.get("rs_score"), 50)),
                    "close": round(float(_clean_val(r.get("close"), 0.0)), 2),
                    "ret_1d": round(float(_clean_val(r.get("ret_1d"), 0.0)), 2),
                    "ret_1m": round(float(_clean_val(r.get("ret_1m"), 0.0)), 2),
                    "ret_3m": round(float(_clean_val(r.get("ret_3m"), 0.0)), 2),
                })

    return {
        "sector_summary": sector_summary,
        "theme_summary": theme_summary,
        "constituents": constituents,
    }


# ==============================================================================
# Watchlist Persistence & Defaults
# ==============================================================================

def get_tier1_ep_candidates(max_items: int = 20) -> List[Dict[str, Any]]:
    """Gathers latest Tier 1 EP stocks across both active in-flight setups (serve_optimized_ep)
    and confirmed historical trades (optimized_ep_strategy_trades.parquet)."""
    load_universe_metadata()
    candidates: Dict[str, Dict[str, Any]] = {}

    # 1. Active in-flight trades & coiling setups from serve_optimized_ep
    try:
        import serve_optimized_ep
        active_items = serve_optimized_ep.get_active_watchlist(force_reload=True)
        for a in active_items:
            if a.get("is_tier1"):
                sym = str(a.get("symbol", "")).strip().upper()
                dt = str(a.get("ep_date", ""))
                if sym and dt:
                    candidates[sym] = {
                        "symbol": sym,
                        "ep_date": dt,
                        "gap_pct": round(float(_clean_val(a.get("gap_pct"), 0.0)), 1),
                        "rvol": round(float(_clean_val(a.get("rvol"), 0.0)), 1),
                        "status": str(a.get("status", "Active Long")),
                    }
    except Exception as e:
        print(f"Notice: could not load active Tier 1 EPs from serve_optimized_ep: {e}")

    # 2. Historical confirmed Tier 1 trades
    opt_df = get_opt_df()
    if not opt_df.empty and "is_tier1" in opt_df.columns:
        hist_t1 = opt_df[opt_df["is_tier1"] == True]
        for _, r in hist_t1.iterrows():
            sym = str(r.get("symbol", "")).strip().upper()
            dt = str(r.get("ep_date", ""))
            if sym and dt:
                if sym not in candidates or dt > candidates[sym]["ep_date"]:
                    candidates[sym] = {
                        "symbol": sym,
                        "ep_date": dt,
                        "gap_pct": round(float(_clean_val(r.get("gap_pct"), 0.0)), 1),
                        "rvol": round(float(_clean_val(r.get("rvol"), 0.0)), 1),
                        "status": str(r.get("entry_status", "Confirmed Trade")),
                    }

    sorted_cands = sorted(candidates.values(), key=lambda x: x["ep_date"], reverse=True)
    return sorted_cands[:max_items]


def sync_tier1_ep_watchlist(max_items: int = 20) -> Dict[str, Any]:
    """Updates the '🎯 Tier 1 EP Focus' watchlist (id: 'wl_tier1') in data/user_watchlists.json
    with the latest Tier 1 EP stocks discovered across active and historical trades.
    Preserves existing user flags and custom notes where present.
    """
    candidates = get_tier1_ep_candidates(max_items=max_items)
    if not candidates:
        return {"status": "no_candidates", "total_items": 0, "new_items_added": 0}

    wl_data = load_watchlists()
    groups = wl_data.get("groups", [])
    tier1_group = None
    for g in groups:
        if g.get("id") == "wl_tier1" or "tier 1" in str(g.get("name", "")).lower():
            tier1_group = g
            break

    if tier1_group is None:
        tier1_group = {"id": "wl_tier1", "name": "🎯 Tier 1 EP Focus", "items": []}
        groups.insert(0, tier1_group)
        wl_data["groups"] = groups

    existing_items = tier1_group.get("items", [])
    existing_map = {str(it.get("id", "")).upper(): it for it in existing_items if it.get("id")}

    new_items = []
    added_count = 0
    updated_count = 0

    for cand in candidates:
        sym = cand["symbol"]
        ep_dt = cand["ep_date"]
        gap = cand["gap_pct"]
        rvol = cand["rvol"]
        def_note = f"Tier 1 EP on {ep_dt} (+{gap}% Gap, {rvol}x RVOL)"
        name_val = _NAMES_MAP.get(sym, sym)

        if sym in existing_map:
            old_item = existing_map[sym]
            flag_val = old_item.get("flag", "green")
            old_note = str(old_item.get("notes", "")).strip()
            if old_note and not old_note.startswith("Tier 1 EP on"):
                notes_val = old_note
            else:
                notes_val = def_note
            updated_count += 1
        else:
            flag_val = "green"
            notes_val = def_note
            added_count += 1

        new_items.append({
            "id": sym,
            "type": "stock",
            "name": name_val,
            "flag": flag_val,
            "notes": notes_val,
        })

    tier1_group["items"] = new_items
    save_watchlists(wl_data)

    latest = candidates[0] if candidates else None
    return {
        "status": "ok",
        "group_id": tier1_group.get("id"),
        "total_items": len(new_items),
        "new_items_added": added_count,
        "existing_items_updated": updated_count,
        "latest_ep_symbol": latest["symbol"] if latest else None,
        "latest_ep_date": latest["ep_date"] if latest else None,
        "symbols": [x["id"] for x in new_items],
    }


def sync_martin_luk_watchlists(max_items: int = 25) -> Dict[str, Any]:
    """Synchronizes Martin Luk's '👑 Consider Long' and '🔻 Consider Short' watchlists

    into data/user_watchlists.json based on data/watchlists/luk_summary.json.
    """
    summary_path = DATA_DIR / "watchlists" / "luk_summary.json"
    if not summary_path.exists():
        try:
            import build_luk_watchlists
            build_luk_watchlists.run_luk_pipeline(max_symbols=500)
        except Exception:
            return {"status": "error", "error": "luk_summary.json not found and build failed"}

    try:
        with open(summary_path, "r") as f:
            luk_data = json.load(f)
    except Exception as e:
        return {"status": "error", "error": f"Failed reading luk_summary.json: {e}"}

    top_longs = luk_data.get("top_consider_long", [])[:max_items]
    top_shorts = luk_data.get("top_consider_short", [])[:max_items]

    wl_data = load_watchlists()
    groups = wl_data.get("groups", [])
    group_map = {str(g.get("id", "")): g for g in groups}

    # 1. Consider Long Group
    long_group = group_map.get("wl_luk_long")
    if long_group is None:
        long_group = {"id": "wl_luk_long", "name": "👑 Martin Luk: Consider Long", "items": []}
        groups.insert(1, long_group)
        group_map["wl_luk_long"] = long_group

    new_long_items = []
    for item in top_longs:
        sym = item["symbol"]
        setup = item.get("setup", {})
        trig = setup.get("trigger_price")
        stop = setup.get("stop_price")
        risk = setup.get("risk_pct")
        comp = setup.get("compression", "Coil")
        note = f"AVWAP Handshake ({comp}) | Buy > {trig} | Stop {stop} ({risk}%)"
        new_long_items.append({
            "id": sym,
            "type": "stock",
            "name": _NAMES_MAP.get(sym, sym),
            "flag": "green",
            "notes": note,
        })
    long_group["items"] = new_long_items

    # 2. Consider Short Group
    short_group = group_map.get("wl_luk_short")
    if short_group is None:
        short_group = {"id": "wl_luk_short", "name": "🔻 Martin Luk: Consider Short", "items": []}
        groups.insert(2, short_group)
        group_map["wl_luk_short"] = short_group

    new_short_items = []
    for item in top_shorts:
        sym = item["symbol"]
        setup = item.get("setup", {})
        trig = setup.get("trigger_price")
        stop = setup.get("stop_price")
        risk = setup.get("risk_pct")
        stype = "Weak Bounce" if setup.get("setup_type") == "WEAK_BOUNCE_INTO_RESISTANCE" else "Climax Short"
        note = f"{stype} | Short < {trig} | Stop {stop} ({risk}%)"
        new_short_items.append({
            "id": sym,
            "type": "stock",
            "name": _NAMES_MAP.get(sym, sym),
            "flag": "red",
            "notes": note,
        })
    short_group["items"] = new_short_items

    save_watchlists(wl_data)
    return {
        "status": "ok",
        "long_items_count": len(new_long_items),
        "short_items_count": len(new_short_items),
        "market_regime": luk_data.get("market_regime", {}),
    }


def get_default_watchlists() -> Dict[str, Any]:
    """Builds pre-seeded institutional watchlists on first launch."""
    # Pull top recent Tier 1 / Institutional Core EP stocks if available
    tier1_items = []
    candidates = get_tier1_ep_candidates(max_items=20)
    for c in candidates:
        sym = c["symbol"]
        dt = c["ep_date"]
        gap = c["gap_pct"]
        rvol = c["rvol"]
        tier1_items.append({
            "id": sym,
            "type": "stock",
            "name": _NAMES_MAP.get(sym, sym),
            "flag": "green",
            "notes": f"Tier 1 EP on {dt} (+{gap}% Gap, {rvol}x RVOL)",
        })

    if not tier1_items:
        for sym in ["NVDA", "PLTR", "APP", "RDDT", "ALAB", "SMCI", "ARM", "CRWD"]:
            tier1_items.append({
                "id": sym,
                "type": "stock",
                "name": _NAMES_MAP.get(sym, sym),
                "flag": "green",
                "notes": "High RS Institutional Leader",
            })

    spdr_items = [
        {"id": "SPY", "type": "etf", "name": "SPDR S&P 500 ETF Trust", "flag": "blue", "notes": "S&P 500 Benchmark"},
        {"id": "QQQ", "type": "etf", "name": "Invesco QQQ Trust", "flag": "blue", "notes": "Nasdaq 100 Benchmark"},
        {"id": "IWM", "type": "etf", "name": "iShares Russell 2000 ETF", "flag": "blue", "notes": "Small Cap Risk Appetite"},
        {"id": "XBI", "type": "etf", "name": "SPDR S&P Biotech ETF", "flag": "green", "notes": "Equal-Weight Biotech Bellwether"},
        {"id": "SMH", "type": "etf", "name": "VanEck Semiconductor ETF", "flag": "green", "notes": "Semiconductor Leadership"},
        {"id": "XLK", "type": "etf", "name": "Technology Select Sector SPDR Fund", "flag": "amber", "notes": "SPDR Technology"},
        {"id": "IGV", "type": "etf", "name": "iShares Expanded Tech-Software Sector ETF", "flag": "amber", "notes": "Enterprise Software"},
        {"id": "XLV", "type": "etf", "name": "Health Care Select Sector SPDR Fund", "flag": "none", "notes": "SPDR Healthcare"},
        {"id": "XLF", "type": "etf", "name": "Financial Select Sector SPDR Fund", "flag": "none", "notes": "SPDR Financials"},
        {"id": "KRE", "type": "etf", "name": "SPDR S&P Regional Banking ETF", "flag": "none", "notes": "SPDR Regional Banks"},
        {"id": "XLE", "type": "etf", "name": "Energy Select Sector SPDR Fund", "flag": "none", "notes": "SPDR Energy"},
        {"id": "XLI", "type": "etf", "name": "Industrial Select Sector SPDR Fund", "flag": "none", "notes": "SPDR Industrials"},
        {"id": "XAR", "type": "etf", "name": "SPDR S&P Aerospace & Defense ETF", "flag": "none", "notes": "SPDR Defense"},
        {"id": "XME", "type": "etf", "name": "SPDR S&P Metals & Mining ETF", "flag": "none", "notes": "SPDR Metals & Mining"},
        {"id": "XHB", "type": "etf", "name": "SPDR S&P Homebuilders ETF", "flag": "none", "notes": "SPDR Homebuilders"},
        {"id": "URA", "type": "etf", "name": "Global X Uranium ETF", "flag": "purple", "notes": "Nuclear & Uranium"},
        {"id": "GDX", "type": "etf", "name": "VanEck Gold Miners ETF", "flag": "amber", "notes": "Gold Miners"},
    ]

    theme_sector_items = [
        {"id": "SECTOR:Biotechnology", "type": "sector", "name": "Biotechnology (Sector Index)", "flag": "green", "notes": "Equal-weight Biotech composite"},
        {"id": "SECTOR:Semiconductors", "type": "sector", "name": "Semiconductors (Sector Index)", "flag": "green", "notes": "Equal-weight Semis composite"},
        {"id": "SECTOR:Aerospace & Defense", "type": "sector", "name": "Aerospace & Defense (Sector Index)", "flag": "amber", "notes": "Defense & Space composite"},
        {"id": "SECTOR:Software - Infrastructure", "type": "sector", "name": "Software - Infrastructure (Sector Index)", "flag": "blue", "notes": "Infra Software composite"},
        {"id": "THEME:Artificial Intelligence", "type": "theme", "name": "Artificial Intelligence (Theme Index)", "flag": "green", "notes": "AI Theme Equal-Weight Index"},
        {"id": "THEME:Cybersecurity", "type": "theme", "name": "Cybersecurity (Theme Index)", "flag": "blue", "notes": "Cybersecurity Theme Index"},
        {"id": "THEME:Uranium & Nuclear", "type": "theme", "name": "Uranium & Nuclear (Theme Index)", "flag": "purple", "notes": "Nuclear Power & SMRs"},
        {"id": "THEME:Cloud Computing", "type": "theme", "name": "Cloud Computing (Theme Index)", "flag": "none", "notes": "Cloud SaaS & Infra"},
        {"id": "THEME:Defense & Aerospace", "type": "theme", "name": "Defense & Aerospace (Theme Index)", "flag": "none", "notes": "Defense Tech"},
    ]

    ratio_items = [
        {"id": "RATIO:XBI|SPY", "type": "ratio", "name": "XBI ÷ SPY", "flag": "green", "notes": "Biotech Relative Strength vs S&P 500"},
        {"id": "RATIO:SMH|QQQ", "type": "ratio", "name": "SMH ÷ QQQ", "flag": "green", "notes": "Semiconductors vs Nasdaq 100"},
        {"id": "RATIO:IWM|SPY", "type": "ratio", "name": "IWM ÷ SPY", "flag": "blue", "notes": "Small Caps vs Large Caps Breadth"},
        {"id": "RATIO:RSP|SPY", "type": "ratio", "name": "RSP ÷ SPY", "flag": "blue", "notes": "Equal-Weight vs Cap-Weight S&P 500"},
        {"id": "RATIO:SECTOR:Biotechnology|XBI", "type": "ratio", "name": "SEC:Biotechnology ÷ XBI", "flag": "purple", "notes": "Our Biotech Universe vs SPDR XBI"},
        {"id": "RATIO:THEME:Artificial Intelligence|QQQ", "type": "ratio", "name": "THM:Artificial Intelligence ÷ QQQ", "flag": "amber", "notes": "AI Theme Index vs QQQ"},
        {"id": "RATIO:XLY|XLP", "type": "ratio", "name": "XLY ÷ XLP", "flag": "none", "notes": "Discretionary vs Staples Risk-On Gauge"},
    ]

    industry_etf_items = [
        {"id": "IGF", "type": "etf", "name": "iShares Global Infrastructure ETF", "flag": "green", "notes": "Global Infrastructure Assets"},
        {"id": "PHO", "type": "etf", "name": "Invesco Water Resources ETF", "flag": "green", "notes": "Water Purification & Infrastructure"},
        {"id": "USO", "type": "etf", "name": "United States Oil Fund", "flag": "green", "notes": "Crude Oil Commodity"},
        {"id": "FCG", "type": "etf", "name": "First Trust Natural Gas ETF", "flag": "green", "notes": "Natural Gas E&P"},
        {"id": "WCLD", "type": "etf", "name": "WisdomTree Cloud Computing Fund", "flag": "green", "notes": "Cloud Tech & SaaS"},
        {"id": "IHI", "type": "etf", "name": "iShares U.S. Medical Devices ETF", "flag": "green", "notes": "Med-Tech & Surgical Equipment"},
        {"id": "XSW", "type": "etf", "name": "SPDR S&P Software & Services ETF", "flag": "green", "notes": "Software (Equal-Weight)"},
        {"id": "BUG", "type": "etf", "name": "Global X Cybersecurity ETF", "flag": "green", "notes": "Pure Cybersecurity Software"},
        {"id": "TLT", "type": "etf", "name": "iShares 20+ Year Treasury Bond ETF", "flag": "none", "notes": "20+ Year Treasury Bonds"},
        {"id": "CLOU", "type": "etf", "name": "Global X Cloud Computing ETF", "flag": "green", "notes": "Cloud Infrastructure & SaaS"},
        {"id": "IHF", "type": "etf", "name": "iShares U.S. Healthcare Providers ETF", "flag": "none", "notes": "Health Care Providers"},
        {"id": "PBJ", "type": "etf", "name": "Invesco Dynamic Food & Beverage ETF", "flag": "none", "notes": "Food & Beverage"},
        {"id": "XHS", "type": "etf", "name": "SPDR S&P Health Care Services ETF", "flag": "none", "notes": "Healthcare Facilities & Services"},
        {"id": "OIH", "type": "etf", "name": "VanEck Oil Services ETF", "flag": "amber", "notes": "Large-Cap Oil Services"},
        {"id": "SCHH", "type": "etf", "name": "Schwab U.S. REIT ETF", "flag": "none", "notes": "U.S. REITs"},
        {"id": "ITB", "type": "etf", "name": "iShares U.S. Home Construction ETF", "flag": "amber", "notes": "Homebuilders"},
        {"id": "KRE", "type": "etf", "name": "SPDR S&P Regional Banking ETF", "flag": "amber", "notes": "Regional Banks"},
        {"id": "XOP", "type": "etf", "name": "SPDR S&P Oil & Gas Exploration ETF", "flag": "amber", "notes": "Oil & Gas E&P"},
        {"id": "XHE", "type": "etf", "name": "SPDR S&P Health Care Equipment ETF", "flag": "none", "notes": "Health Devices"},
        {"id": "KBE", "type": "etf", "name": "SPDR S&P Bank ETF", "flag": "none", "notes": "Large-cap Banking"},
        {"id": "XRT", "type": "etf", "name": "SPDR S&P Retail ETF", "flag": "none", "notes": "Retail"},
        {"id": "IBUY", "type": "etf", "name": "Amplify Online Retail ETF", "flag": "none", "notes": "Global E-commerce"},
        {"id": "KIE", "type": "etf", "name": "SPDR S&P Insurance ETF", "flag": "none", "notes": "Insurance"},
        {"id": "PPH", "type": "etf", "name": "VanEck Pharmaceutical ETF", "flag": "none", "notes": "Large-Cap Pharmaceutical"},
        {"id": "PEJ", "type": "etf", "name": "Invesco Dynamic Leisure & Entertainment", "flag": "none", "notes": "Leisure & Travel"},
        {"id": "BETZ", "type": "etf", "name": "Roundhill Sports Betting & iGaming ETF", "flag": "purple", "notes": "Sports Betting"},
        {"id": "IPAY", "type": "etf", "name": "Amplify Mobile Payments ETF", "flag": "none", "notes": "Digital Payments & Fintech"},
        {"id": "EWZ", "type": "etf", "name": "iShares MSCI Brazil ETF", "flag": "none", "notes": "Brazilian Equities"},
        {"id": "XHB", "type": "etf", "name": "SPDR S&P Homebuilders ETF", "flag": "none", "notes": "Homebuilders (Equal)"},
        {"id": "SHLD", "type": "etf", "name": "Global X Defense Tech ETF", "flag": "amber", "notes": "Global Defense Tech"},
        {"id": "PBE", "type": "etf", "name": "Invesco Dynamic Biotechnology ETF", "flag": "none", "notes": "Dynamic Biotech"},
        {"id": "IGV", "type": "etf", "name": "iShares Expanded Tech-Software ETF", "flag": "green", "notes": "US Tech/Software"},
        {"id": "CIBR", "type": "etf", "name": "First Trust NASDAQ Cybersecurity ETF", "flag": "green", "notes": "Cybersecurity Software & Infra"},
        {"id": "ILF", "type": "etf", "name": "iShares Latin America 40 ETF", "flag": "none", "notes": "Latin America 40"},
        {"id": "IBB", "type": "etf", "name": "iShares Biotechnology ETF", "flag": "none", "notes": "Biotech Megacap"},
        {"id": "AMLP", "type": "etf", "name": "ALPS Alerian MLP ETF", "flag": "none", "notes": "Energy MLPs & Pipelines"},
        {"id": "FFTY", "type": "etf", "name": "Innovator IBD 50 ETF", "flag": "none", "notes": "IBD 50 Growth Momentum"},
        {"id": "XES", "type": "etf", "name": "SPDR S&P Oil & Gas Equipment ETF", "flag": "none", "notes": "Oil & Gas Equip & Services"},
        {"id": "GENZ", "type": "etf", "name": "VanEck Video Gaming & eSports ETF", "flag": "none", "notes": "Global Gaming & Casinos"},
        {"id": "KCE", "type": "etf", "name": "SPDR S&P Capital Markets ETF", "flag": "none", "notes": "Capital Markets & Financial Services"},
        {"id": "UFO", "type": "etf", "name": "Procure Space ETF", "flag": "purple", "notes": "Space Industry"},
        {"id": "MOO", "type": "etf", "name": "VanEck Agribusiness ETF", "flag": "none", "notes": "Global Agricultural Producers"},
        {"id": "ARKG", "type": "etf", "name": "ARK Genomic Revolution ETF", "flag": "none", "notes": "ARK Genomics"},
        {"id": "IYT", "type": "etf", "name": "iShares U.S. Transportation ETF", "flag": "none", "notes": "Transportation"},
    ]

    return {
        "active_group_id": "wl_industry_etfs",
        "groups": [
            {"id": "wl_tier1", "name": "🎯 Tier 1 EP Focus", "items": tier1_items},
            {"id": "wl_industry_etfs", "name": "🏆 Industry & Thematic Groups (44)", "items": industry_etf_items},
            {"id": "wl_spdr", "name": "🏛️ SPDR & Sector ETFs", "items": spdr_items},
            {"id": "wl_themes", "name": "🔥 Leading Sectors & Themes", "items": theme_sector_items},
            {"id": "wl_ratios", "name": "⚖️ Key Ratio Charts", "items": ratio_items},
        ],
    }


def load_watchlists() -> Dict[str, Any]:
    if WATCHLISTS_FILE.exists():
        try:
            with open(WATCHLISTS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "groups" in data and isinstance(data["groups"], list):
                return data
        except Exception as e:
            print(f"Warning: could not load {WATCHLISTS_FILE}: {e}")
    default_wl = get_default_watchlists()
    save_watchlists(default_wl)
    return default_wl


def save_watchlists(data: Dict[str, Any]) -> None:
    WATCHLISTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(WATCHLISTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def enrich_watchlist_items(groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Enriches watchlist items with live 1D/1M/3M return & RS score badges for fast sidebar rendering."""
    rs_df = get_rs_df()
    rs_lookup: Dict[str, Dict[str, Any]] = {}
    if not rs_df.empty and "symbol" in rs_df.columns:
        for r in rs_df.to_dict("records"):
            rs_lookup[str(r["symbol"])] = {
                "close": round(float(_clean_val(r.get("close"), 0.0)), 2),
                "ret_1d": round(float(_clean_val(r.get("ret_1d"), 0.0)), 2),
                "ret_1m": round(float(_clean_val(r.get("ret_1m"), 0.0)), 2),
                "ret_3m": round(float(_clean_val(r.get("ret_3m"), 0.0)), 2),
                "rs_score": int(_clean_val(r.get("rs_score"), 50)),
                "adr_pct": round(float(_clean_val(r.get("adr_pct"), 0.0)), 2) if _clean_val(r.get("adr_pct")) is not None else None,
                "ext_sma50_adr": round(float(_clean_val(r.get("ext_sma50_adr"), 0.0)), 2) if _clean_val(r.get("ext_sma50_adr")) is not None else None,
            }

    eng = thematic_engine.get_thematic_engine()
    sec_scores = eng.scores.get("sectors", {}) if eng else {}
    thm_scores = eng.scores.get("themes", {}) if eng else {}
    enriched_groups = []
    for grp in groups:
        new_items = []
        for item in grp.get("items", []):
            item_copy = dict(item)
            parsed = parse_asset_id(item_copy.get("id", ""))
            item_copy["type"] = parsed["type"]
            item_copy["name"] = item_copy.get("name") or parsed["name"]
            item_copy["short_label"] = format_asset_short_label(parsed["id"])

            if parsed["type"] in ("stock", "etf"):
                sym = parsed["key"]
                if sym in rs_lookup:
                    item_copy.update(rs_lookup[sym])
                else:
                    b = datastore.load_bars(sym)
                    if b is not None and len(b) >= 2:
                        c = b["close"].to_numpy(dtype=np.float64)
                        item_copy["close"] = round(float(c[-1]), 2)
                        item_copy["ret_1d"] = round(float((c[-1] / c[-2] - 1.0) * 100.0), 2)
                        item_copy["ret_1m"] = round(float((c[-1] / c[-min(len(c), 22)] - 1.0) * 100.0), 2)
                        if len(b) >= 20:
                            t20 = b.tail(20)
                            rng20 = float(((t20["high"] - t20["low"]) / t20["close"].replace(0, np.nan)).mean())
                            if pd.notna(rng20) and rng20 > 0:
                                item_copy["adr_pct"] = round(rng20 * 100.0, 2)
                                d_atr = float(c[-1] * rng20)
                                if d_atr > 0 and len(b) >= 20:
                                    s50 = float(b["close"].rolling(50, min_periods=10).mean().iloc[-1])
                                    item_copy["ext_sma50_adr"] = round((c[-1] - s50) / d_atr, 2)
                with _TWS_LOCK:
                    dev_b = dict(_TWS_PORTFOLIO_DEV_BARS[sym]) if (_TWS_POLLING_ENABLED and sym in _TWS_PORTFOLIO_DEV_BARS) else None
                    piv_s = dict(_TWS_PIVOT_SCORES[sym]) if (_TWS_POLLING_ENABLED and sym in _TWS_PIVOT_SCORES) else None
                if dev_b and dev_b.get("close", 0.0) > 0:
                    item_copy["close"] = round(float(dev_b["close"]), 2)
                    if dev_b.get("ret_1d") is not None:
                        item_copy["ret_1d"] = round(float(dev_b["ret_1d"]), 2)
                    item_copy["live_bar"] = dev_b
                if piv_s:
                    item_copy["live_pivot"] = piv_s
                if nq_ml_engine.is_intraday_futures_symbol(sym):
                    if piv_s and piv_s.get("nq_intraday"):
                        item_copy["nq_intraday"] = piv_s["nq_intraday"]
                    else:
                        try:
                            item_copy["nq_intraday"] = nq_ml_engine.evaluate_nq_realtime_multi_tf(
                                live_bar=dev_b, threshold_pct=50.0, horizon_k=8, symbol=sym
                            )
                        except Exception:
                            pass
            elif parsed["type"] == "sector" and parsed["key"] in sec_scores:
                sr = sec_scores[parsed["key"]]
                item_copy["ret_1d"] = round(float(_clean_val(sr.get("w1_ret"), 0.0)) / 5.0, 2)
                item_copy["ret_1m"] = round(float(_clean_val(sr.get("m1_ret"), 0.0)), 2)
                item_copy["ret_3m"] = round(float(_clean_val(sr.get("m3_ret"), 0.0)), 2)
                item_copy["rs_score"] = int(round(float(_clean_val(sr.get("m3_pct"), 50.0))))
            elif parsed["type"] == "theme" and parsed["key"] in thm_scores:
                tr = thm_scores[parsed["key"]]
                item_copy["ret_1d"] = round(float(_clean_val(tr.get("w1_ret"), 0.0)) / 5.0, 2)
                item_copy["ret_1m"] = round(float(_clean_val(tr.get("m1_ret"), 0.0)), 2)
                item_copy["ret_3m"] = round(float(_clean_val(tr.get("m3_ret"), 0.0)), 2)
                item_copy["rs_score"] = int(round(float(_clean_val(tr.get("m3_pct"), 50.0))))
            new_items.append(item_copy)
        enriched_groups.append({
            "id": grp.get("id"),
            "name": grp.get("name"),
            "items": new_items,
        })
    return enriched_groups


# ==============================================================================
# Catalog Builder (Stocks, SPDR/Sector ETFs, Sectors, Themes)
# ==============================================================================

def build_catalog() -> Dict[str, Any]:
    global _CATALOG_CACHE
    now = time.time()
    if _CATALOG_CACHE is not None and (now - _CATALOG_CACHE[0] < 600):
        return _CATALOG_CACHE[1]

    labels.load()
    load_universe_metadata()
    rs_df = get_rs_df()
    eng = thematic_engine.get_thematic_engine()
    sec_scores = eng.scores.get("sectors", {}) if eng else {}
    thm_scores = eng.scores.get("themes", {}) if eng else {}
    active_set = get_active_universe_symbols()
    import universe as uni
    active_stocks_set = {s for s in active_set if not uni.is_future(s) and s not in _ETF_SET and s not in SPDR_ETF_META}

    rs_map: Dict[str, Dict[str, Any]] = {}
    if not rs_df.empty and "symbol" in rs_df.columns:
        for _, r in rs_df.iterrows():
            s = str(r["symbol"])
            if active_set and s not in active_set:
                continue
            c_val = round(float(_clean_val(r.get("close"), 0.0)), 2)
            adr_val = round(float(_clean_val(r.get("adr_pct"), 0.0)), 2) if _clean_val(r.get("adr_pct")) is not None else None
            ext50_val = round(float(_clean_val(r.get("ext_sma50_adr"), 0.0)), 2) if _clean_val(r.get("ext_sma50_adr")) is not None else None
            rs_map[s] = {
                "symbol": s,
                "name": _NAMES_MAP.get(s, str(r.get("name", s))),
                "rs_score": int(_clean_val(r.get("rs_score"), 50)),
                "close": c_val,
                "ret_1d": round(float(_clean_val(r.get("ret_1d"), 0.0)), 2),
                "ret_1w": round(float(_clean_val(r.get("ret_1w"), 0.0)), 2),
                "ret_3w": round(float(_clean_val(r.get("ret_3w"), 0.0)), 2),
                "ret_1m": round(float(_clean_val(r.get("ret_1m"), 0.0)), 2),
                "ret_3m": round(float(_clean_val(r.get("ret_3m"), 0.0)), 2),
                "ret_1y": round(float(_clean_val(r.get("ret_1y"), 0.0)), 2),
                "adr_pct": adr_val,
                "ext_sma50_adr": ext50_val,
                "dvol_m": round(float(_clean_val(r.get("dvol_m"), 0.0)), 1),
                "sector": str(r.get("sector") or labels.sector(s) or "Unknown"),
                "theme": str(r.get("theme") or (labels.themes(s) or ["General"])[0]),
            }

    # 1. SPDR & Sector/Industry ETFs + Futures
    etfs_list: List[Dict[str, Any]] = []
    all_etf_syms = list(SPDR_ETF_META.keys()) + sorted([s for s in _ETF_SET if s not in SPDR_ETF_META])
    for sym in all_etf_syms:
        meta = SPDR_ETF_META.get(sym, {})
        base = rs_map.get(sym, {})
        if not base:
            b = datastore.load_bars(sym)
            if (b is None or b.empty) and sym in ("MNQ=F", "NQ", "MNQ"):
                b = datastore.load_bars("NQ=F")
            elif (b is None or b.empty) and sym in ("MGC=F", "GC", "MGC"):
                b = datastore.load_bars("GC=F")
            if b is None or b.empty:
                continue
            c = b["close"].to_numpy(dtype=np.float64)
            etf_adr = None
            etf_ext50 = None
            if len(b) >= 20:
                t20 = b.tail(20)
                rng20 = float(((t20["high"] - t20["low"]) / t20["close"].replace(0, np.nan)).mean())
                if pd.notna(rng20) and rng20 > 0:
                    etf_adr = round(rng20 * 100.0, 2)
                    d_atr = float(c[-1] * rng20)
                    if d_atr > 0 and len(b) >= 20:
                        s50 = float(b["close"].rolling(50, min_periods=10).mean().iloc[-1])
                        etf_ext50 = round((c[-1] - s50) / d_atr, 2)
            base = {
                "symbol": sym,
                "name": meta.get("name") or _NAMES_MAP.get(sym, sym),
                "rs_score": 50,
                "close": round(float(c[-1]), 2),
                "ret_1d": round(float((c[-1] / c[-2] - 1.0) * 100.0), 2) if len(c) >= 2 else 0.0,
                "ret_3w": round(float((c[-1] / c[-min(len(c), 16)] - 1.0) * 100.0), 2) if len(c) >= 5 else 0.0,
                "ret_1m": round(float((c[-1] / c[-min(len(c), 22)] - 1.0) * 100.0), 2) if len(c) >= 5 else 0.0,
                "ret_3m": round(float((c[-1] / c[-min(len(c), 64)] - 1.0) * 100.0), 2) if len(c) >= 10 else 0.0,
                "adr_pct": etf_adr,
                "ext_sma50_adr": etf_ext50,
            }
        etf_stocks = get_etf_constituent_symbols(sym, active_only=True)
        member_count = len(etf_stocks)
        etfs_list.append({
            "id": sym,
            "symbol": sym,
            "type": "etf",
            "name": meta.get("name") or base.get("name") or sym,
            "category": meta.get("category", "Sector / Thematic ETF"),
            "focus": meta.get("focus", base.get("sector", "ETF")),
            "sector": meta.get("linked_sector") or meta.get("focus", "ETF"),
            "member_count": member_count,
            "close": base.get("close", 0.0),
            "ret_1d": base.get("ret_1d", 0.0),
            "ret_3w": base.get("ret_3w", 0.0),
            "ret_1m": base.get("ret_1m", 0.0),
            "ret_3m": base.get("ret_3m", 0.0),
            "rs_score": base.get("rs_score", 50),
            "adr_pct": base.get("adr_pct"),
            "ext_sma50_adr": base.get("ext_sma50_adr"),
        })

    # 2. Sectors (Filtered to active liquid universe)
    sectors_list: List[Dict[str, Any]] = []
    sec_counts: Dict[str, int] = {}
    for s in active_stocks_set:
        sec = labels.sector(s)
        if sec:
            sec_counts[sec] = sec_counts.get(sec, 0) + 1

    all_sector_names = sorted(set(labels.all_sectors()) | set(sec_counts.keys()) | set(sec_scores.keys()))
    for sec_name in all_sector_names:
        s_info = sec_scores.get(sec_name, {})
        score = round(float(_clean_val(s_info.get("score"), 50.0)), 1)
        d1 = round(float(_clean_val(s_info.get("d1_ret"), 0.0)), 2) if _clean_val(s_info.get("d1_ret")) is not None else 0.0
        w1 = round(float(_clean_val(s_info.get("w1_ret"), 0.0)), 2) if _clean_val(s_info.get("w1_ret")) is not None else 0.0
        m1 = round(float(_clean_val(s_info.get("m1_ret"), 0.0)), 2) if _clean_val(s_info.get("m1_ret")) is not None else 0.0
        m3 = round(float(_clean_val(s_info.get("m3_ret"), 0.0)), 2) if _clean_val(s_info.get("m3_ret")) is not None else 0.0
        ytd = round(float(_clean_val(s_info.get("ytd_ret"), 0.0)), 2) if _clean_val(s_info.get("ytd_ret")) is not None else 0.0
        badge_type = str(s_info.get("badge_type", "neutral"))
        primary_archetype = str(s_info.get("primary_archetype", s_info.get("archetype", "Sector")))
        sec_syms = [s for s in labels.tickers_in_sector(sec_name) if s in active_set and not uni.is_future(s)]
        sec_cnt = len(sec_syms) if sec_syms else sec_counts.get(sec_name, 0)
        sectors_list.append({
            "id": f"SECTOR:{sec_name}",
            "symbol": f"SECTOR:{sec_name}",
            "type": "sector",
            "name": sec_name,
            "score": score,
            "rs_score": int(round(float(_clean_val(s_info.get("m3_pct"), 50.0)))),
            "archetype": primary_archetype,
            "badge_type": badge_type,
            "ret_1d": d1,
            "ret_1w": w1,
            "ret_1m": m1,
            "ret_3m": m3,
            "ret_ytd": ytd,
            "member_count": int(sec_cnt),
        })
    sectors_list.sort(key=lambda x: x["score"], reverse=True)

    # 3. Themes (Filtered to active liquid universe)
    themes_list: List[Dict[str, Any]] = []
    thm_counts: Dict[str, int] = {}
    for s in active_stocks_set:
        thms = labels.themes(s) or []
        for t in thms:
            thm_counts[t] = thm_counts.get(t, 0) + 1

    for thm_name in labels.all_themes():
        t_info = thm_scores.get(thm_name, {})
        score = round(float(_clean_val(t_info.get("score"), 50.0)), 1)
        d1 = round(float(_clean_val(t_info.get("d1_ret"), 0.0)), 2) if _clean_val(t_info.get("d1_ret")) is not None else 0.0
        w1 = round(float(_clean_val(t_info.get("w1_ret"), 0.0)), 2) if _clean_val(t_info.get("w1_ret")) is not None else 0.0
        m1 = round(float(_clean_val(t_info.get("m1_ret"), 0.0)), 2) if _clean_val(t_info.get("m1_ret")) is not None else 0.0
        m3 = round(float(_clean_val(t_info.get("m3_ret"), 0.0)), 2) if _clean_val(t_info.get("m3_ret")) is not None else 0.0
        ytd = round(float(_clean_val(t_info.get("ytd_ret"), 0.0)), 2) if _clean_val(t_info.get("ytd_ret")) is not None else 0.0
        badge_type = str(t_info.get("badge_type", "neutral"))
        primary_archetype = str(t_info.get("primary_archetype", t_info.get("archetype", "Theme")))
        thm_syms = [s for s in labels.tickers_in_theme(thm_name) if s in active_set and not uni.is_future(s)]
        thm_cnt = len(thm_syms) if thm_syms else thm_counts.get(thm_name, 0)
        themes_list.append({
            "id": f"THEME:{thm_name}",
            "symbol": f"THEME:{thm_name}",
            "type": "theme",
            "name": thm_name,
            "score": score,
            "rs_score": int(round(float(_clean_val(t_info.get("m3_pct"), 50.0)))),
            "archetype": primary_archetype,
            "badge_type": badge_type,
            "ret_1d": d1,
            "ret_1w": w1,
            "ret_1m": m1,
            "ret_3m": m3,
            "ret_ytd": ytd,
            "member_count": int(thm_cnt),
        })
    themes_list.sort(key=lambda x: x["score"], reverse=True)

    # 4. Stocks (Filtered to active liquid universe, sorted by RS Score desc)
    contr_map = dc_contractions.scan_universe_contractions()
    stocks_list: List[Dict[str, Any]] = []
    for sym, info in rs_map.items():
        if sym in _ETF_SET or sym in SPDR_ETF_META or uni.is_future(sym):
            continue
        if active_set and sym not in active_set:
            continue
        stocks_list.append({
            "id": sym,
            "symbol": sym,
            "type": "stock",
            "name": info["name"],
            "rs_score": info["rs_score"],
            "close": info["close"],
            "ret_1d": info["ret_1d"],
            "ret_3w": info.get("ret_3w", 0.0),
            "ret_1m": info["ret_1m"],
            "ret_3m": info["ret_3m"],
            "dvol_m": info["dvol_m"],
            "adr_pct": info.get("adr_pct"),
            "ext_sma50_adr": info.get("ext_sma50_adr"),
            "sector": info["sector"],
            "theme": info["theme"],
            "contraction": contr_map.get(sym),
        })
    stocks_list.sort(key=lambda x: (x["rs_score"], x["ret_3m"]), reverse=True)

    contracting_count = sum(1 for s in stocks_list if s.get("contraction") and s["contraction"].get("is_active"))
    payload = {
        "etfs": etfs_list,
        "sectors": sectors_list,
        "themes": themes_list,
        "stocks": stocks_list,
        "counts": {
            "stocks": len(stocks_list),
            "contracting": contracting_count,
            "etfs": len(etfs_list),
            "sectors": len(sectors_list),
            "themes": len(themes_list),
        },
    }
    _CATALOG_CACHE = (now, payload)
    return payload


# ==============================================================================
# API Endpoints
# ==============================================================================

@app.route("/api/reload_dataset", methods=["GET", "POST", "OPTIONS"])
def api_reload_dataset():
    """Hot-reloads all in-memory datasets, composite bar caches, and ML pivot models."""
    if request.method == "OPTIONS":
        return jsonify({"status": "ok"})
    global _RS_DF, _EP_DF, _OPT_DF, _EXTREME_PEAK_MODEL, _CATALOG_CACHE, _ACTIVE_UNIVERSE_SET
    _RS_DF = None
    _EP_DF = None
    _OPT_DF = None
    _EXTREME_PEAK_MODEL = None
    _ACTIVE_UNIVERSE_SET = None
    _PIVOT_MODELS_CACHE.clear()
    _COMPOSITE_BAR_CACHE.clear()
    _CATALOG_CACHE = None
    tap._MARKET_SYNC_CACHE = None
    tap._B4_INTRADAY_CACHE.clear()
    nq_ml_engine._NQ_SCORED_RAM_CACHE.clear()
    models_v3 = get_all_pivot_models("v3")
    models_v4 = get_all_pivot_models("v4")
    _RETURNS_SINCE_CACHE.clear()
    cat = build_catalog()
    t1_sync = sync_tier1_ep_watchlist(max_items=20)
    luk_sync = sync_martin_luk_watchlists(max_items=25)
    return jsonify({
        "status": "reloaded",
        "pivot_models_loaded": list(models_v3.keys()),
        "pivot_models_v4_loaded": list(models_v4.keys()),
        "catalog_counts": cat.get("counts", {}),
        "tier1_watchlist": t1_sync,
        "martin_luk_watchlists": luk_sync,
    })


@app.route("/api/martin_luk")
def api_martin_luk():
    summary_path = DATA_DIR / "watchlists" / "luk_summary.json"
    if not summary_path.exists():
        return jsonify({"status": "not_found", "message": "luk_summary.json not generated yet"})
    try:
        with open(summary_path, "r") as f:
            data = json.load(f)
        return jsonify(data)
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/catalog")
def api_catalog():
    cat = build_catalog()
    q = request.args.get("q", "").strip().upper()
    asset_type = request.args.get("type", "all").strip().lower()
    limit = int(request.args.get("limit", "300"))
    contracting_only = request.args.get("contracting", "").strip().lower() in ("1", "true", "yes")
    contraction_type = request.args.get("contraction_type", "all").strip().lower()
    try:
        max_ratio_filter = float(request.args.get("max_ratio", "1.0"))
    except (ValueError, TypeError):
        max_ratio_filter = 1.0

    def _is_contr(s: Dict[str, Any]) -> bool:
        c = s.get("contraction")
        if not c or not c.get("is_contracting") or not c.get("is_active"):
            return False
        if contraction_type not in ("all", "") and str(c.get("type_code")) != contraction_type:
            return False
        if float(c.get("max_ratio", 1.0) or 1.0) > max_ratio_filter:
            return False
        return True

    stocks_base = cat["stocks"]
    if contracting_only:
        stocks_base = [s for s in stocks_base if _is_contr(s)]

    if not q and asset_type == "all":
        # Return full ETFs, Sectors, Themes, and top active liquid stocks by default (sorted by RS score)
        return jsonify({
            "etfs": cat["etfs"],
            "sectors": cat["sectors"],
            "themes": cat["themes"],
            "stocks": stocks_base[:limit],
            "counts": cat["counts"],
        })

    q_variants = {q}
    if q:
        q_variants.add(q.replace("-", "="))
        q_variants.add(q.replace("=", "-"))

    def _match(item: Dict[str, Any]) -> bool:
        if not q:
            return True
        id_u = str(item.get("id", "")).upper()
        sym_u = str(item.get("symbol", "")).upper()
        name_u = str(item.get("name", "")).upper()
        sec_u = str(item.get("sector", "")).upper()
        thm_u = str(item.get("theme", "")).upper()
        foc_u = str(item.get("focus", "")).upper()
        for qv in q_variants:
            if qv in id_u or qv in sym_u or qv in name_u or qv in sec_u or qv in thm_u or qv in foc_u:
                return True
        return False

    matched_etfs = [x for x in cat["etfs"] if _match(x)]
    matched_stocks = [x for x in stocks_base if _match(x)]
    if q and asset_type == "stock":
        # Include matching Futures / ETFs at the top when searching on the Stocks tab so GC=F / GC-F / NQ=F always appear
        matched_stocks = matched_etfs + matched_stocks

    res = {
        "etfs": matched_etfs if asset_type in ("all", "etf", "spdr") else [],
        "sectors": [x for x in cat["sectors"] if _match(x)] if asset_type in ("all", "sector") else [],
        "themes": [x for x in cat["themes"] if _match(x)] if asset_type in ("all", "theme") else [],
        "stocks": matched_stocks[:limit] if asset_type in ("all", "stock") else [],
        "counts": cat["counts"],
    }
    return jsonify(res)


@app.route("/api/contractions")
def api_contractions():
    """Returns all stocks in the active universe currently exhibiting volatility contractions."""
    try:
        fraction = float(request.args.get("fraction", "0.85"))
    except (ValueError, TypeError):
        fraction = 0.85
    try:
        consec = int(request.args.get("consec", "1"))
    except (ValueError, TypeError):
        consec = 1
    vol_filter = request.args.get("vol_filter", "0").strip().lower() in ("1", "true", "yes")
    type_code_str = request.args.get("type", "all").strip().lower()
    try:
        max_age = int(request.args.get("max_age", "15"))
    except (ValueError, TypeError):
        max_age = 15

    results = dc_contractions.scan_universe_contractions(fraction=fraction, consec=consec, vol_filter=vol_filter, max_age_bars=max_age)

    cat = build_catalog()
    stock_info_map = {s["symbol"]: s for s in cat.get("stocks", [])}

    filtered = []
    for sym, c_info in results.items():
        if type_code_str not in ("all", ""):
            if str(c_info.get("type_code")) != type_code_str:
                continue
        base = stock_info_map.get(sym, {})
        merged = {**base, "contraction": c_info, "id": sym, "symbol": sym, "type": "stock"}
        filtered.append(merged)

    # Sort by RS score desc by default
    filtered.sort(key=lambda x: (x.get("rs_score", 50), -float(x.get("contraction", {}).get("max_ratio", 1.0) or 1.0)), reverse=True)

    return jsonify({
        "status": "ok",
        "count": len(filtered),
        "total_universe": len(stock_info_map),
        "stocks": filtered,
    })


@app.route("/api/emerging_board")
def api_emerging_board():
    eng = thematic_engine.get_thematic_engine()
    return jsonify(eng.get_emerging_summary())


@app.route("/api/group_stocks")
def api_group_stocks():
    group = request.args.get("group", "")
    kind = request.args.get("kind", "theme")
    if not group:
        return jsonify({"error": "Missing group"}), 400
    eng = thematic_engine.get_thematic_engine()
    return jsonify(eng.get_group_stocks(group, kind))


_RETURNS_SINCE_CACHE: Dict[str, Dict[str, Any]] = {}


@app.route("/api/returns_since")
def api_returns_since():
    """Calculates percentage return from user-selected baseline date to latest close across active universe."""
    target_date_str = request.args.get("date", "").strip()
    if not target_date_str:
        return jsonify({"status": "error", "error": "Missing 'date' parameter (YYYY-MM-DD)"}), 400

    if target_date_str in _RETURNS_SINCE_CACHE:
        return jsonify(_RETURNS_SINCE_CACHE[target_date_str])

    try:
        t0 = time.time()
        target_dt = pd.Timestamp(target_date_str)
        files = sorted(Path("data/rs_history").glob("rs_*.parquet"))
        if not files:
            return jsonify({"status": "error", "error": "No rs_history files found"}), 500

        # Latest session
        latest_file = files[-1]
        df_latest_all = pd.read_parquet(latest_file, columns=["date", "symbol", "close"])
        latest_dates = df_latest_all["date"].drop_duplicates().sort_values().tolist()
        latest_dt = latest_dates[-1]
        df_latest = df_latest_all[df_latest_all["date"] == latest_dt].set_index("symbol")["close"]

        # Target year file
        target_year = target_dt.year
        target_file = Path(f"data/rs_history/rs_{target_year}.parquet")
        if not target_file.exists():
            target_file = files[0]

        df_base_all = pd.read_parquet(target_file, columns=["date", "symbol", "close"])
        dates = df_base_all["date"].drop_duplicates().sort_values().tolist()
        chosen_dt = None
        for d in dates:
            if pd.Timestamp(d) >= target_dt:
                chosen_dt = d
                break
        if chosen_dt is None:
            chosen_dt = dates[-1]

        df_base = df_base_all[df_base_all["date"] == chosen_dt].set_index("symbol")["close"]
        common = df_base.index.intersection(df_latest.index)
        valid_syms = common[df_base.loc[common] > 0]
        rets = ((df_latest.loc[valid_syms] / df_base.loc[valid_syms] - 1.0) * 100.0).round(2).to_dict()

        chosen_str = pd.Timestamp(chosen_dt).strftime("%Y-%m-%d")
        latest_str = pd.Timestamp(latest_dt).strftime("%Y-%m-%d")

        res = {
            "status": "ok",
            "target_date": target_date_str,
            "baseline_date": chosen_str,
            "latest_date": latest_str,
            "count": len(rets),
            "elapsed_ms": round((time.time() - t0) * 1000, 1),
            "returns": rets,
        }
        _RETURNS_SINCE_CACHE[target_date_str] = res
        return jsonify(res)
    except Exception as e:
        logger.error(f"Error computing returns since {target_date_str}: {e}")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/watchlists", methods=["GET", "POST"])
def api_watchlists():
    wl_data = load_watchlists()
    if request.method == "GET":
        enriched = enrich_watchlist_items(wl_data.get("groups", []))
        return jsonify({
            "active_group_id": wl_data.get("active_group_id", enriched[0]["id"] if enriched else ""),
            "groups": enriched,
        })

    body = request.get_json(force=True) or {}
    action = body.get("action", "save_all")

    groups = wl_data.get("groups", [])

    if action == "save_all":
        if "groups" in body and isinstance(body["groups"], list):
            # Strip transient live fields before saving
            clean_groups = []
            for g in body["groups"]:
                clean_items = []
                for it in g.get("items", []):
                    clean_items.append({
                        "id": it.get("id"),
                        "type": it.get("type", parse_asset_id(it.get("id", ""))["type"]),
                        "name": it.get("name", ""),
                        "flag": it.get("flag", "none"),
                        "notes": it.get("notes", ""),
                    })
                clean_groups.append({
                    "id": g.get("id") or f"wl_{int(time.time()*1000)}",
                    "name": g.get("name", "Watchlist"),
                    "items": clean_items,
                })
            wl_data["groups"] = clean_groups
        if "active_group_id" in body:
            wl_data["active_group_id"] = body["active_group_id"]

    elif action == "create_group":
        name = (body.get("name") or "New Watchlist").strip()
        new_id = f"wl_{int(time.time() * 1000)}"
        groups.append({"id": new_id, "name": name, "items": []})
        wl_data["active_group_id"] = new_id

    elif action == "rename_group":
        gid = body.get("group_id")
        new_name = (body.get("name") or "").strip()
        for g in groups:
            if g["id"] == gid and new_name:
                g["name"] = new_name

    elif action == "delete_group":
        gid = body.get("group_id")
        if len(groups) > 1:
            wl_data["groups"] = [g for g in groups if g["id"] != gid]
            if wl_data.get("active_group_id") == gid:
                wl_data["active_group_id"] = wl_data["groups"][0]["id"]

    elif action == "add_item":
        gid = body.get("group_id") or wl_data.get("active_group_id")
        asset_id = (body.get("id") or body.get("symbol") or "").strip()
        if asset_id:
            parsed = parse_asset_id(asset_id)
            target_grp = next((g for g in groups if g["id"] == gid), groups[0] if groups else None)
            if target_grp is not None:
                existing = next((it for it in target_grp["items"] if it["id"] == parsed["id"]), None)
                if not existing:
                    target_grp["items"].append({
                        "id": parsed["id"],
                        "type": parsed["type"],
                        "name": body.get("name") or parsed["name"],
                        "flag": body.get("flag", "none"),
                        "notes": body.get("notes", ""),
                    })

    elif action == "remove_item":
        gid = body.get("group_id") or wl_data.get("active_group_id")
        asset_id = (body.get("id") or body.get("symbol") or "").strip()
        for g in groups:
            if g["id"] == gid:
                g["items"] = [it for it in g["items"] if it["id"] != asset_id]

    elif action == "update_item":
        gid = body.get("group_id") or wl_data.get("active_group_id")
        asset_id = (body.get("id") or body.get("symbol") or "").strip()
        for g in groups:
            if not gid or g["id"] == gid:
                for it in g["items"]:
                    if it["id"] == asset_id:
                        if "flag" in body:
                            it["flag"] = body["flag"]
                        if "notes" in body:
                            it["notes"] = body["notes"]

    save_watchlists(wl_data)
    _sync_tws_watchlist_membership(body.get("group_id") or wl_data.get("active_group_id"))
    enriched = enrich_watchlist_items(wl_data.get("groups", []))
    return jsonify({
        "status": "ok",
        "active_group_id": wl_data.get("active_group_id", enriched[0]["id"] if enriched else ""),
        "groups": enriched,
    })


def _parse_spans(raw_str: str, defaults: List[int]) -> List[int]:
    if not raw_str:
        return list(defaults)
    parts = [p.strip() for p in raw_str.split(",") if p.strip()]
    out: List[int] = []
    for idx, d_val in enumerate(defaults):
        if idx < len(parts):
            try:
                val = max(2, min(500, int(parts[idx])))
                out.append(val)
            except (ValueError, TypeError):
                out.append(d_val)
        else:
            out.append(d_val)
    return out


def _build_nq_intraday_chart_payload(
    part_a_id: str,
    interval: str,
    history_window: str,
    ema_spans: List[int],
    sma_spans: List[int],
    larsson_fastest: int,
    horizon_k: int = 8,
    model_ver: str = "current",
) -> Tuple[Optional[Dict[str, Any]], int]:
    """Builds the `/api/chart` response payload for `15m`, `1h`, or `4h` NQ/MNQ intraday intervals,
    complete with snapped Pivot High/Low markers and actionable Entry, Stop-Loss, Target 1, Target 2,
    and Time Stop trade plans."""
    tf = interval.lower().strip()
    sym_root = nq_ml_engine.get_futures_prefix(part_a_id).upper()
    is_trendlab = str(model_ver or "").strip().lower() in ("trendlab", "pine", "swings")
    is_wickless = str(model_ver or "").strip().lower() in ("wickless", "at_extreme", "extreme", "nowick", "no_wick")
    nq_ml_engine.ensure_nq_intraday_uptodate(max_age_sec=35.0, symbol=part_a_id)
    df_tf = nq_ml_engine.get_cached_nq_scored_df(tf, symbol=part_a_id)
    if df_tf is None or df_tf.empty:
        return {"error": f"No {sym_root} {tf} scored dataset found"}, 404

    df_daily, meta_a = resolve_asset_bars(part_a_id)
    perf_a = compute_series_performance(df_daily, meta_a) if (df_daily is not None and not df_daily.empty) else {}
    context_a = get_constituents_and_context(meta_a)

    with _TWS_LOCK:
        dev_bar = (
            dict(_TWS_PORTFOLIO_DEV_BARS[part_a_id])
            if (_TWS_POLLING_ENABLED and part_a_id in _TWS_PORTFOLIO_DEV_BARS)
            else None
        )

    nq_rt = nq_ml_engine.evaluate_nq_realtime_multi_tf(
        live_bar=dev_bar, threshold_pct=50.0, horizon_k=horizon_k, symbol=part_a_id, use_wickless=is_wickless
    )

    tf_window_map = {
        "5m": {"3m": 360, "6m": 720, "1y": 1400, "2y": 2400, "5y": 3600, "10y": 5000, "max": 5000, "full": 5000, "all": 5000},
        "15m": {"3m": 180, "6m": 380, "1y": 780, "2y": 1400, "5y": 2400, "10y": 3600, "max": 3600, "full": 3600, "all": 3600},
        "1h": {"3m": 160, "6m": 360, "1y": 720, "2y": 1400, "5y": 2400, "10y": 3600, "max": 3600, "full": 3600, "all": 3600},
        "4h": {"3m": 140, "6m": 300, "1y": 600, "2y": 1200, "5y": 2200, "10y": 3600, "max": 3600, "full": 3600, "all": 3600},
    }
    max_bars = tf_window_map.get(tf, {}).get(history_window, 1400)
    tail_pad = min(len(df_tf), max_bars + 250)
    df_ind = df_tf.iloc[-tail_pad:].copy()

    # If live developing bar is active, re-score the developing bar and reflect its OHLC + probabilities on df_ind
    if dev_bar and dev_bar.get("close", 0.0) > 0 and not df_ind.empty:
        scored_last = nq_ml_engine._score_live_bar_override_on_tf(
            df_tf, tf, dev_bar, symbol=part_a_id, use_wickless=is_wickless
        )
        last_idx = df_ind.index[-1]
        for col in scored_last.index:
            if col in df_ind.columns:
                col_dtype = df_ind[col].dtype
                val = scored_last[col]
                if np.issubdtype(col_dtype, np.floating):
                    df_ind.loc[last_idx, col] = np.asarray(val, dtype=col_dtype).item()
                elif np.issubdtype(col_dtype, np.integer):
                    df_ind.loc[last_idx, col] = int(val)
                else:
                    df_ind.loc[last_idx, col] = val

    ema_series_list = [df_ind["close"].ewm(span=sp, adjust=False).mean() for sp in ema_spans]
    sma_series_list = [df_ind["close"].rolling(sp, min_periods=5).mean() for sp in sma_spans]
    vol_sma20_s = df_ind["volume"].rolling(20, min_periods=5).mean()

    if larsson_fastest == 32:
        larsson_spans = (32, 35, 50, 58)
    elif larsson_fastest <= 20:
        larsson_spans = (
            larsson_fastest,
            int(round(larsson_fastest * 1.5)),
            int(round(larsson_fastest * 2.0)),
            int(round(larsson_fastest * 2.625)),
        )
    else:
        larsson_spans = (
            larsson_fastest,
            int(round(larsson_fastest * 35.0 / 32.0)),
            int(round(larsson_fastest * 50.0 / 32.0)),
            int(round(larsson_fastest * 58.0 / 32.0)),
        )

    s1, s2, s3, s4 = larsson_spans
    e1 = scanner_core._pine_ema(df_ind["close"], s1)
    e2 = scanner_core._pine_ema(df_ind["close"], s2)
    e3 = scanner_core._pine_ema(df_ind["close"], s3)
    e4 = scanner_core._pine_ema(df_ind["close"], s4)

    bullish = (e1 >= e2) & (e2 >= e3) & (e3 >= e4)
    bearish = (e1 < e2) & (e2 < e3) & (e3 < e4)
    valid_l = e1.notna() & e2.notna() & e3.notna() & e4.notna()

    l_state = pd.Series("gray", index=df_ind.index)
    l_state[valid_l & bullish] = "yellow"
    l_state[valid_l & bearish] = "blue"

    if is_trendlab:
        try:
            import train_trendlab_pivot_models as tpm
            p_hi_ind, p_lo_ind = tpm.predict_trendlab_probabilities(df_ind, symbol=part_a_id)
            df_ind["prob_trendlab_hi"] = p_hi_ind
            df_ind["prob_trendlab_lo"] = p_lo_ind
            hi_col = "prob_trendlab_hi"
            lo_col = "prob_trendlab_lo"
        except Exception:
            hi_col = "prob_pivot_high"
            lo_col = "prob_pivot_low"
    elif is_wickless:
        hi_col = "prob_pivot_high_extreme" if "prob_pivot_high_extreme" in df_ind.columns else "prob_pivot_high"
        lo_col = "prob_pivot_low_extreme" if "prob_pivot_low_extreme" in df_ind.columns else "prob_pivot_low"
    else:
        hi_col = "prob_pivot_high" if "prob_pivot_high" in df_ind.columns else "prob_pivot_high_extreme"
        lo_col = "prob_pivot_low" if "prob_pivot_low" in df_ind.columns else "prob_pivot_low_extreme"

    df_view = df_ind.iloc[-max_bars:] if len(df_ind) > max_bars else df_ind

    maj_top_col = "prob_major_top_extreme" if "prob_major_top_extreme" in df_view.columns else "prob_maj_ut_top_extreme"
    maj_bot_col = "prob_major_bottom_extreme" if "prob_major_bottom_extreme" in df_view.columns else "prob_maj_dt_low_extreme"

    bars = []
    volume = []
    vol_ma20_data = []
    emas_data: List[List[Dict[str, Any]]] = [[], [], [], []]
    smas_data: List[List[Dict[str, Any]]] = [[], []]
    larsson_data = []
    series_data = []

    dec = 3 if nq_ml_engine.is_si_symbol(part_a_id) else 2
    for idx, r in df_view.iterrows():
        t_sec = int(idx.timestamp())
        t_str = idx.strftime("%Y-%m-%d %H:%M")
        o = round(float(r["open"]), dec)
        h = round(float(r["high"]), dec)
        l = round(float(r["low"]), dec)
        c = round(float(r["close"]), dec)
        v = float(r["volume"]) if pd.notna(r["volume"]) else 0.0

        bars.append({"time": t_sec, "time_str": t_str, "open": o, "high": h, "low": l, "close": c})
        volume.append({
            "time": t_sec,
            "value": round(v, 0),
            "color": "rgba(16,185,129,0.50)" if c >= o else "rgba(239,68,68,0.50)",
        })

        v_ma = vol_sma20_s.loc[idx]
        if pd.notna(v_ma):
            vol_ma20_data.append({"time": t_sec, "value": round(float(v_ma), 0)})
        for slot_i in range(4):
            val_e = ema_series_list[slot_i].loc[idx]
            if pd.notna(val_e):
                emas_data[slot_i].append({"time": t_sec, "value": round(float(val_e), 2)})
        for slot_j in range(2):
            val_s = sma_series_list[slot_j].loc[idx]
            if pd.notna(val_s):
                smas_data[slot_j].append({"time": t_sec, "value": round(float(val_s), 2)})

        f_val = round(float(e1.loc[idx]), 2) if pd.notna(e1.loc[idx]) else None
        s_val = round(float(e4.loc[idx]), 2) if pd.notna(e4.loc[idx]) else None
        larsson_data.append({
            "time": t_sec,
            "fast": f_val,
            "slow": s_val,
            "value": f_val,
            "state": str(l_state.loc[idx]),
        })

        p_hi_pct = round(float(r.get("prob_pivot_high", r.get(hi_col, 0.0))) * 100.0, 1)
        p_lo_pct = round(float(r.get("prob_pivot_low", r.get(lo_col, 0.0))) * 100.0, 1)
        p_hi_ex = round(float(r.get("prob_pivot_high_extreme", r.get(hi_col, 0.0))) * 100.0, 1)
        p_lo_ex = round(float(r.get("prob_pivot_low_extreme", r.get(lo_col, 0.0))) * 100.0, 1)
        p_mt_ex = round(float(r.get(maj_top_col, 0.0)) * 100.0, 1) if maj_top_col in r.index else 0.0
        p_mb_ex = round(float(r.get(maj_bot_col, 0.0)) * 100.0, 1) if maj_bot_col in r.index else 0.0
        s50_v = float(r.get("sma50_px", c))
        reg_bar = "UT" if c >= s50_v else "DT"
        eff_hi = p_hi_ex if is_wickless else p_hi_pct
        eff_lo = p_lo_ex if is_wickless else p_lo_pct

        mfe_s = float(r.get(f"pred_mfe_short_{horizon_k}b_atr", r.get("pred_mfe_short_8b_atr", r.get("pred_mfe_short_4b_atr", 0.0))))
        mae_s = float(r.get(f"pred_mae_short_{horizon_k}b_atr", r.get("pred_mae_short_8b_atr", r.get("pred_mae_short_4b_atr", 0.0))))
        mfe_l = float(r.get(f"pred_mfe_long_{horizon_k}b_atr", r.get("pred_mfe_long_8b_atr", r.get("pred_mfe_long_4b_atr", 0.0))))
        mae_l = float(r.get(f"pred_mae_long_{horizon_k}b_atr", r.get("pred_mae_long_8b_atr", r.get("pred_mae_long_4b_atr", 0.0))))
        atr_val = float(r.get("atr14_pts", r.get("atr14", r.get("atr", 0.0))))

        if eff_hi >= eff_lo:
            act_mfe = mfe_s
            act_mae = mae_s
            act_mfe_pts = mfe_s * atr_val if atr_val > 0 else 0.0
            act_mae_pts = mae_s * atr_val if atr_val > 0 else 0.0
            act_dir = "SHORT"
        else:
            act_mfe = mfe_l
            act_mae = mae_l
            act_mfe_pts = mfe_l * atr_val if atr_val > 0 else 0.0
            act_mae_pts = mae_l * atr_val if atr_val > 0 else 0.0
            act_dir = "LONG"

        series_data.append({
            "time": t_sec,
            "time_str": t_str,
            "prob": eff_hi,
            "at_high": p_hi_ex,
            "full_bar": p_hi_pct,
            "ut_high": eff_hi,
            "ut_low": eff_lo,
            "dt_high": eff_hi,
            "dt_low": eff_lo,
            "maj_ut_top": p_mt_ex,
            "maj_dt_low": p_mb_ex,
            "regime": reg_bar,
            "mfe": round(act_mfe, 2),
            "mae": round(act_mae, 2),
            "mfe_pts": round(act_mfe_pts, 1) if atr_val > 0 else None,
            "mae_pts": round(act_mae_pts, 1) if atr_val > 0 else None,
            "mfe_dir": act_dir,
            "mfe_hi": round(mfe_s, 2),
            "mae_hi": round(mae_s, 2),
            "mfe_lo": round(mfe_l, 2),
            "mae_lo": round(mae_l, 2),
            "mfe_hi_pts": round(mfe_s * atr_val, 1) if atr_val > 0 else None,
            "mae_hi_pts": round(mae_s * atr_val, 1) if atr_val > 0 else None,
            "mfe_lo_pts": round(mfe_l * atr_val, 1) if atr_val > 0 else None,
            "mae_lo_pts": round(mae_l * atr_val, 1) if atr_val > 0 else None,
            "atr_pts": round(atr_val, 2),
        })

    tf_info = nq_rt.get("timeframes", {}).get(tf, {})
    active_plan = tf_info.get("trade_plan") or nq_rt.get("best_trade_plan") or {}
    active_bar_ts = active_plan.get("bar_timestamp")
    active_is_hi = bool(active_plan.get("is_high_pivot", active_plan.get("direction") == "SHORT"))

    # Extract snapped Pivot High, Pivot Low, Major Top, Major Bottom, HL Floor, and LL Ceiling events across df_view with full Trade Plans
    ut_high_events: List[Dict[str, Any]] = []
    ut_low_events: List[Dict[str, Any]] = []
    maj_ut_top_events: List[Dict[str, Any]] = []
    maj_dt_low_events: List[Dict[str, Any]] = []
    hl_floor_events: List[Dict[str, Any]] = []
    ll_ceiling_events: List[Dict[str, Any]] = []

    hi_arr = (
        np.nan_to_num(df_view[hi_col].to_numpy(dtype=np.float64), nan=0.0) * 100.0
        if hi_col in df_view.columns
        else np.zeros(len(df_view), dtype=np.float64)
    )
    lo_arr = (
        np.nan_to_num(df_view[lo_col].to_numpy(dtype=np.float64), nan=0.0) * 100.0
        if lo_col in df_view.columns
        else np.zeros(len(df_view), dtype=np.float64)
    )

    hl_col = "prob_hl_floor_extreme" if is_wickless else "prob_hl_floor"
    ll_col = "prob_ll_ceiling_extreme" if is_wickless else "prob_ll_ceiling"
    hl_arr = (
        np.nan_to_num(df_view[hl_col].to_numpy(dtype=np.float64), nan=0.0) * 100.0
        if hl_col in df_view.columns
        else np.zeros(len(df_view), dtype=np.float64)
    )
    ll_arr = (
        np.nan_to_num(df_view[ll_col].to_numpy(dtype=np.float64), nan=0.0) * 100.0
        if ll_col in df_view.columns
        else np.zeros(len(df_view), dtype=np.float64)
    )

    maj_top_col = "prob_major_top_extreme" if "prob_major_top_extreme" in df_view.columns else "prob_maj_ut_top_extreme"
    maj_bot_col = "prob_major_bottom_extreme" if "prob_major_bottom_extreme" in df_view.columns else "prob_maj_dt_low_extreme"
    maj_top_arr = (
        np.nan_to_num(df_view[maj_top_col].to_numpy(dtype=np.float64), nan=0.0) * 100.0
        if maj_top_col in df_view.columns
        else np.zeros(len(df_view), dtype=np.float64)
    )
    maj_bot_arr = (
        np.nan_to_num(df_view[maj_bot_col].to_numpy(dtype=np.float64), nan=0.0) * 100.0
        if maj_bot_col in df_view.columns
        else np.zeros(len(df_view), dtype=np.float64)
    )
    tf_delta_map = {
        "5m": pd.Timedelta(minutes=5),
        "15m": pd.Timedelta(minutes=15),
        "1h": pd.Timedelta(hours=1),
        "4h": pd.Timedelta(hours=4),
    }
    bar_delta = tf_delta_map.get(tf, pd.Timedelta(minutes=15))

    with _TWS_LOCK:
        live_tf_alerts = [
            dict(a) for a in _TWS_ALERTS
            if a.get("symbol") == part_a_id and str(a.get("timeframe", "")).lower() == tf
        ]

    df_5m_tail: Optional[pd.DataFrame] = None
    p_5m_tail = Path(f"data/bars_15m/{part_a_id}.parquet")
    if p_5m_tail.exists():
        try:
            df_5m_tail = pd.read_parquet(p_5m_tail, columns=["high", "low"]).tail(3000)
        except Exception:
            try:
                df_5m_tail = pd.read_parquet(p_5m_tail).tail(3000)
            except Exception:
                df_5m_tail = None

    n_v = len(df_view)
    for i in range(n_v):
        idx_i = df_view.index[i]
        t_sec = int(idx_i.timestamp())
        t_str = idx_i.strftime("%Y-%m-%d %H:%M")
        close_dt = idx_i + bar_delta
        close_time_str = close_dt.strftime("%H:%M ET")
        row_i = df_view.iloc[i]
        is_act_hi = bool(active_bar_ts == t_sec and active_is_hi)
        is_act_lo = bool(active_bar_ts == t_sec and not active_is_hi)
        hi_val = round(float(row_i["high"]), dec)
        lo_val = round(float(row_i["low"]), dec)
        cl_val = round(float(row_i["close"]), dec)

        # Pure ML detection: emit event for any bar where the ML model detects a pivot candidate (>= 20%)
        # with ZERO post-hoc future filtering so the user can accurately evaluate what the ML detected at that time.
        if hi_arr[i] >= 20.0:
            plan_i = dict(active_plan) if is_act_hi else nq_ml_engine.compute_nq_trade_plan(
                row_i, tf=tf, is_high_pivot=True, horizon_k=horizon_k, symbol=part_a_id, use_wickless=is_wickless
            )
            prob_v = round(float(hi_arr[i]), 1)

            t_touch_str = None
            if df_5m_tail is not None and not df_5m_tail.empty:
                sub_5m_b = df_5m_tail.loc[idx_i : close_dt - pd.Timedelta(seconds=1)]
                if not sub_5m_b.empty:
                    idx_touch = sub_5m_b["high"].idxmax()
                    t_touch_str = idx_touch.strftime("%H:%M ET")
            if not t_touch_str:
                frac = float(row_i.get("m1_high_time_frac", 0.0))
                min_off = int(round(frac * (bar_delta.total_seconds() / 60.0)))
                t_touch_dt = idx_i + pd.Timedelta(minutes=min_off)
                t_touch_str = t_touch_dt.strftime("%H:%M ET")

            matching_al = None
            if is_act_hi or (i == n_v - 1 and dev_bar):
                for a in reversed(live_tf_alerts):
                    if a.get("is_high_pivot", True):
                        matching_al = a
                        break

            if matching_al:
                t_badge = f"Live {matching_al.get('time_et', 'ET')}"
                det_px = round(float(matching_al.get("current_price", cl_val)), dec)
                ext_px = round(float(matching_al.get("extreme_price", matching_al.get("bar_price", hi_val))), dec)
            elif is_act_hi:
                t_badge = f"Live {t_str[-5:]} ET"
                det_px = plan_i["entry_price"]
                ext_px = hi_val
            elif is_wickless:
                t_badge = f"Touch {t_touch_str}"
                det_px = hi_val
                ext_px = hi_val
            else:
                t_badge = f"Close {close_time_str}"
                det_px = cl_val
                ext_px = hi_val

            plan_i["bar_time"] = t_str
            plan_i["bar_timestamp"] = t_sec
            plan_i["time_badge"] = t_badge
            plan_i["entry_px"] = det_px

            ut_high_events.append({
                "date": t_sec,
                "time_str": t_str,
                "time_badge": t_badge,
                "earliest_time": t_touch_str if is_wickless else close_time_str,
                "earliest_price": det_px,
                "extreme_price": ext_px,
                "touch_time": f"Touch {t_touch_str}",
                "touch_price": hi_val,
                "reversal_time": f"Close {close_time_str}",
                "reversal_price": cl_val,
                "type": "ut_high",
                "timeframe": tf,
                "is_active_plan": is_act_hi,
                "is_wickless": is_wickless,
                "prob_pct": prob_v,
                "at_extreme_pct": round(float(row_i.get("prob_pivot_high_extreme", 0.0)) * 100.0, 1),
                "full_bar_pct": round(float(row_i.get("prob_pivot_high", 0.0)) * 100.0, 1),
                "high": hi_val,
                "low": lo_val,
                "close": cl_val,
                "intrabar_trigger_price": det_px,
                "trigger_prices_by_thr": {str(thr_k): det_px for thr_k in range(20, 86, 5)},
                "trade_plan": plan_i,
            })

        if lo_arr[i] >= 20.0:
            plan_i = dict(active_plan) if is_act_lo else nq_ml_engine.compute_nq_trade_plan(
                row_i, tf=tf, is_high_pivot=False, horizon_k=horizon_k, symbol=part_a_id, use_wickless=is_wickless
            )
            prob_v = round(float(lo_arr[i]), 1)

            t_touch_str = None
            if df_5m_tail is not None and not df_5m_tail.empty:
                sub_5m_b = df_5m_tail.loc[idx_i : close_dt - pd.Timedelta(seconds=1)]
                if not sub_5m_b.empty:
                    idx_touch = sub_5m_b["low"].idxmin()
                    t_touch_str = idx_touch.strftime("%H:%M ET")
            if not t_touch_str:
                frac = float(row_i.get("m1_low_time_frac", 0.0))
                min_off = int(round(frac * (bar_delta.total_seconds() / 60.0)))
                t_touch_dt = idx_i + pd.Timedelta(minutes=min_off)
                t_touch_str = t_touch_dt.strftime("%H:%M ET")

            matching_al = None
            if is_act_lo or (i == n_v - 1 and dev_bar):
                for a in reversed(live_tf_alerts):
                    if not a.get("is_high_pivot", False):
                        matching_al = a
                        break

            if matching_al:
                t_badge = f"Live {matching_al.get('time_et', 'ET')}"
                det_px = round(float(matching_al.get("current_price", cl_val)), dec)
                ext_px = round(float(matching_al.get("extreme_price", matching_al.get("bar_price", lo_val))), dec)
            elif is_act_lo:
                t_badge = f"Live {t_str[-5:]} ET"
                det_px = plan_i["entry_price"]
                ext_px = lo_val
            elif is_wickless:
                t_badge = f"Touch {t_touch_str}"
                det_px = lo_val
                ext_px = lo_val
            else:
                t_badge = f"Close {close_time_str}"
                det_px = cl_val
                ext_px = lo_val

            plan_i["bar_time"] = t_str
            plan_i["bar_timestamp"] = t_sec
            plan_i["time_badge"] = t_badge
            plan_i["entry_px"] = det_px

            ut_low_events.append({
                "date": t_sec,
                "time_str": t_str,
                "time_badge": t_badge,
                "earliest_time": t_touch_str if is_wickless else close_time_str,
                "earliest_price": det_px,
                "extreme_price": ext_px,
                "touch_time": f"Touch {t_touch_str}",
                "touch_price": lo_val,
                "reversal_time": f"Close {close_time_str}",
                "reversal_price": cl_val,
                "type": "ut_low",
                "timeframe": tf,
                "is_active_plan": is_act_lo,
                "is_wickless": is_wickless,
                "prob_pct": prob_v,
                "at_extreme_pct": round(float(row_i.get("prob_pivot_low_extreme", 0.0)) * 100.0, 1),
                "full_bar_pct": round(float(row_i.get("prob_pivot_low", 0.0)) * 100.0, 1),
                "high": hi_val,
                "low": lo_val,
                "close": cl_val,
                "intrabar_trigger_price": det_px,
                "trigger_prices_by_thr": {str(thr_k): det_px for thr_k in range(20, 86, 5)},
                "trade_plan": plan_i,
            })

        # Major Reversals
        if maj_top_arr[i] >= 20.0:
            plan_i = nq_ml_engine.compute_nq_trade_plan(
                row_i, tf=tf, is_high_pivot=True, horizon_k=horizon_k, symbol=part_a_id, use_wickless=is_wickless
            )
            prob_v = round(float(maj_top_arr[i]), 1)
            t_badge = "Touch" if is_wickless else f"Close {close_time_str}"
            det_px = hi_val if is_wickless else cl_val
            plan_i["bar_time"] = t_str
            plan_i["bar_timestamp"] = t_sec
            plan_i["time_badge"] = t_badge
            plan_i["entry_px"] = det_px

            maj_ut_top_events.append({
                "date": t_sec,
                "time_str": t_str,
                "time_badge": t_badge,
                "earliest_time": t_badge,
                "earliest_price": det_px,
                "extreme_price": hi_val,
                "touch_time": "Touch",
                "touch_price": hi_val,
                "reversal_time": f"Close {close_time_str}",
                "reversal_price": cl_val,
                "type": "maj_ut_top",
                "timeframe": tf,
                "is_active_plan": False,
                "is_wickless": is_wickless,
                "prob_pct": prob_v,
                "at_extreme_pct": prob_v,
                "full_bar_pct": prob_v,
                "high": hi_val,
                "low": lo_val,
                "close": cl_val,
                "intrabar_trigger_price": det_px,
                "trigger_prices_by_thr": {str(thr_k): det_px for thr_k in range(20, 86, 5)},
                "trade_plan": plan_i,
            })

        if maj_bot_arr[i] >= 20.0:
            plan_i = nq_ml_engine.compute_nq_trade_plan(
                row_i, tf=tf, is_high_pivot=False, horizon_k=horizon_k, symbol=part_a_id, use_wickless=is_wickless
            )
            prob_v = round(float(maj_bot_arr[i]), 1)
            t_badge = "Touch" if is_wickless else f"Close {close_time_str}"
            det_px = lo_val if is_wickless else cl_val
            plan_i["bar_time"] = t_str
            plan_i["bar_timestamp"] = t_sec
            plan_i["time_badge"] = t_badge
            plan_i["entry_px"] = det_px

            maj_dt_low_events.append({
                "date": t_sec,
                "time_str": t_str,
                "time_badge": t_badge,
                "earliest_time": t_badge,
                "earliest_price": det_px,
                "extreme_price": lo_val,
                "touch_time": "Touch",
                "touch_price": lo_val,
                "reversal_time": f"Close {close_time_str}",
                "reversal_price": cl_val,
                "type": "maj_dt_low",
                "timeframe": tf,
                "is_active_plan": False,
                "is_wickless": is_wickless,
                "prob_pct": prob_v,
                "at_extreme_pct": prob_v,
                "full_bar_pct": prob_v,
                "high": hi_val,
                "low": lo_val,
                "close": cl_val,
                "intrabar_trigger_price": det_px,
                "trigger_prices_by_thr": {str(thr_k): det_px for thr_k in range(20, 86, 5)},
                "trade_plan": plan_i,
            })

        if hl_arr[i] >= 20.0:
            prob_v = round(float(hl_arr[i]), 1)
            t_touch_str_lo = None
            if df_5m_tail is not None and not df_5m_tail.empty:
                sub_5m_b = df_5m_tail.loc[idx_i : close_dt - pd.Timedelta(seconds=1)]
                if not sub_5m_b.empty:
                    idx_touch = sub_5m_b["low"].idxmin()
                    t_touch_str_lo = idx_touch.strftime("%H:%M ET")
            if not t_touch_str_lo:
                frac = float(row_i.get("m1_low_time_frac", 0.0))
                min_off = int(round(frac * (bar_delta.total_seconds() / 60.0)))
                t_touch_dt = idx_i + pd.Timedelta(minutes=min_off)
                t_touch_str_lo = t_touch_dt.strftime("%H:%M ET")

            t_badge = f"Touch {t_touch_str_lo}" if is_wickless else f"Close {close_time_str}"
            det_px = lo_val
            hl_floor_events.append({
                "date": t_sec,
                "time_str": t_str,
                "time_badge": t_badge,
                "earliest_time": t_touch_str_lo if is_wickless else close_time_str,
                "earliest_price": det_px,
                "extreme_price": lo_val,
                "touch_time": f"Touch {t_touch_str_lo}",
                "touch_price": lo_val,
                "reversal_time": f"Close {close_time_str}",
                "reversal_price": cl_val,
                "type": "hl_floor",
                "timeframe": tf,
                "is_active_plan": False,
                "is_wickless": is_wickless,
                "prob_pct": prob_v,
                "at_extreme_pct": round(float(row_i.get("prob_hl_floor_extreme", 0.0)) * 100.0, 1),
                "full_bar_pct": round(float(row_i.get("prob_hl_floor", 0.0)) * 100.0, 1),
                "high": hi_val,
                "low": lo_val,
                "close": cl_val,
                "intrabar_trigger_price": det_px,
                "trigger_prices_by_thr": {str(thr_k): det_px for thr_k in range(20, 86, 5)},
            })

        if ll_arr[i] >= 20.0:
            prob_v = round(float(ll_arr[i]), 1)
            t_touch_str_hi = None
            if df_5m_tail is not None and not df_5m_tail.empty:
                sub_5m_b = df_5m_tail.loc[idx_i : close_dt - pd.Timedelta(seconds=1)]
                if not sub_5m_b.empty:
                    idx_touch = sub_5m_b["high"].idxmax()
                    t_touch_str_hi = idx_touch.strftime("%H:%M ET")
            if not t_touch_str_hi:
                frac = float(row_i.get("m1_high_time_frac", 0.0))
                min_off = int(round(frac * (bar_delta.total_seconds() / 60.0)))
                t_touch_dt = idx_i + pd.Timedelta(minutes=min_off)
                t_touch_str_hi = t_touch_dt.strftime("%H:%M ET")

            t_badge = f"Touch {t_touch_str_hi}" if is_wickless else f"Close {close_time_str}"
            det_px = hi_val
            ll_ceiling_events.append({
                "date": t_sec,
                "time_str": t_str,
                "time_badge": t_badge,
                "earliest_time": t_touch_str_hi if is_wickless else close_time_str,
                "earliest_price": det_px,
                "extreme_price": hi_val,
                "touch_time": f"Touch {t_touch_str_hi}",
                "touch_price": hi_val,
                "reversal_time": f"Close {close_time_str}",
                "reversal_price": cl_val,
                "type": "ll_ceiling",
                "timeframe": tf,
                "is_active_plan": False,
                "is_wickless": is_wickless,
                "prob_pct": prob_v,
                "at_extreme_pct": round(float(row_i.get("prob_ll_ceiling_extreme", 0.0)) * 100.0, 1),
                "full_bar_pct": round(float(row_i.get("prob_ll_ceiling", 0.0)) * 100.0, 1),
                "high": hi_val,
                "low": lo_val,
                "close": cl_val,
                "intrabar_trigger_price": det_px,
                "trigger_prices_by_thr": {str(thr_k): det_px for thr_k in range(20, 86, 5)},
            })

    last_r = df_view.iloc[-1]
    curr_hi = round(float(last_r.get(hi_col, 0.0)) * 100.0, 1)
    curr_lo = round(float(last_r.get(lo_col, 0.0)) * 100.0, 1)
    peak5_hi = round(float(df_view[hi_col].tail(8).max() if hi_col in df_view.columns else 0.0) * 100.0, 1)
    peak5_lo = round(float(df_view[lo_col].tail(8).max() if lo_col in df_view.columns else 0.0) * 100.0, 1)

    curr_maj_top = round(float(last_r.get("prob_major_top_extreme", last_r.get("prob_maj_ut_top_extreme", 0.0))) * 100.0, 1)
    curr_maj_bot = round(float(last_r.get("prob_major_bottom_extreme", last_r.get("prob_maj_dt_low_extreme", 0.0))) * 100.0, 1)
    peak5_maj_top = round(float(df_view[maj_top_col].tail(8).max() if maj_top_col in df_view.columns else 0.0) * 100.0, 1)
    peak5_maj_bot = round(float(df_view[maj_bot_col].tail(8).max() if maj_bot_col in df_view.columns else 0.0) * 100.0, 1)

    curr_hl_floor = round(float(last_r.get(hl_col, 0.0)) * 100.0, 1)
    curr_ll_ceil = round(float(last_r.get(ll_col, 0.0)) * 100.0, 1)
    peak5_hl_floor = round(float(df_view[hl_col].tail(8).max() if hl_col in df_view.columns else 0.0) * 100.0, 1)
    peak5_ll_ceil = round(float(df_view[ll_col].tail(8).max() if ll_col in df_view.columns else 0.0) * 100.0, 1)

    is_ut_now = float(last_r["close"]) >= float(last_r.get("sma50_px", last_r["close"]))
    default_atr = 0.25 if sym_root == "CL" else (120.0 if sym_root == "BTC" else (5.0 if sym_root == "GC" else (0.20 if sym_root == "SI" else 25.0)))

    exhaustion_data = {
        "model_ver": "trendlab" if is_trendlab else (f"{sym_root.lower()}_{tf}_wickless" if is_wickless else f"{sym_root.lower()}_{tf}"),
        "is_wickless": is_wickless,
        "model_mode": "wickless" if is_wickless else "current",
        "is_nq_intraday": True,
        "timeframe": tf,
        "regime": "uptrend" if is_ut_now else "downtrend",
        "adr_pct": perf_a.get("adr_pct", 1.25 if sym_root == "GC" else 1.85),
        "atr_ratio": 1.0,
        "auto_thresholds": dict(DEFAULT_MODEL_THRESHOLDS),
        "default_thresholds": dict(DEFAULT_MODEL_THRESHOLDS),
        "current_prob_pct": max(curr_hi, curr_lo),
        "at_high_prob_pct": round(float(last_r.get("prob_pivot_high_extreme", last_r.get(hi_col, 0.0))) * 100.0, 1),
        "full_bar_prob_pct": round(float(last_r.get("prob_pivot_high", last_r.get(hi_col, 0.0))) * 100.0, 1),
        "peak_5d_prob_pct": max(peak5_hi, peak5_lo),
        "peak_20d_prob_pct": round(float(df_view[hi_col].tail(24).max() if hi_col in df_view.columns else 0.0) * 100.0, 1),
        "pivots_current": {
            "ut_high": curr_hi,
            "ut_low": curr_lo,
            "dt_high": curr_hi,
            "dt_low": curr_lo,
            "maj_ut_top": curr_maj_top,
            "maj_dt_low": curr_maj_bot,
            "hl_floor": curr_hl_floor,
            "ll_ceiling": curr_ll_ceil,
        },
        "pivots_5d_peak": {
            "ut_high": peak5_hi,
            "ut_low": peak5_lo,
            "dt_high": peak5_hi,
            "dt_low": peak5_lo,
            "maj_ut_top": peak5_maj_top,
            "maj_dt_low": peak5_maj_bot,
            "hl_floor": peak5_hl_floor,
            "ll_ceiling": peak5_ll_ceil,
        },
        "status": "climax" if peak5_hi >= 50.0 else ("pivot_low" if peak5_lo >= 50.0 else "healthy"),
        "action_label": active_plan.get("trade_plan_text", f"{sym_root} [{tf.upper()}] Intraday Pivot Monitor"),
        "anchor_mode": f"{sym_root} {tf.upper()} (ATR14: {nq_ml_engine._safe_float(last_r.get('atr14_pts'), default_atr):.1f} pts)",
        "rsi14": nq_ml_engine._safe_float(last_r.get("rsi14_high", last_r.get("rsi14")), 50.0, 1),
        "rsi14_low": nq_ml_engine._safe_float(last_r.get("rsi14_low", last_r.get("rsi14")), 50.0, 1),
        "rsi14_close": nq_ml_engine._safe_float(last_r.get("rsi14"), 50.0, 1),
        "rsi5": nq_ml_engine._safe_float(last_r.get("rsi5_high"), 50.0, 1),
        "rsi5_low": nq_ml_engine._safe_float(last_r.get("rsi5_low"), 50.0, 1),
        "ob75_target_price": nq_ml_engine._safe_float(last_r.get("ob75_px"), 0.0, 2),
        "os25_target_price": nq_ml_engine._safe_float(last_r.get("os25_px"), 0.0, 2),
        "ext_ema10_adr": round((float(last_r["high"]) - nq_ml_engine._safe_float(last_r.get("ema10_px"), float(last_r["close"]))) / max(0.5, nq_ml_engine._safe_float(last_r.get("atr14_pts"), default_atr)), 2),
        "ext_ema20_adr": round((float(last_r["high"]) - nq_ml_engine._safe_float(last_r.get("ema20_px"), float(last_r["close"]))) / max(0.5, nq_ml_engine._safe_float(last_r.get("atr14_pts"), default_atr)), 2),
        "ext_sma50_adr": round((float(last_r["high"]) - nq_ml_engine._safe_float(last_r.get("sma50_px"), float(last_r["close"]))) / max(0.5, nq_ml_engine._safe_float(last_r.get("atr14_pts"), default_atr)), 2),
        "low_dist_ema20_adr": round((float(last_r["low"]) - nq_ml_engine._safe_float(last_r.get("ema20_px"), float(last_r["close"]))) / max(0.5, nq_ml_engine._safe_float(last_r.get("atr14_pts"), default_atr)), 2),
        "upper_wick_pct": round((float(last_r["high"]) - max(float(last_r["open"]), float(last_r["close"]))) / max(0.10, float(last_r["high"]) - float(last_r["low"])) * 100.0, 1),
        "lower_wick_pct": round((min(float(last_r["open"]), float(last_r["close"])) - float(last_r["low"])) / max(0.10, float(last_r["high"]) - float(last_r["low"])) * 100.0, 1),
        "rvol": nq_ml_engine._safe_float(last_r.get("tod_rvol"), 1.0, 2),
        "consec_rsi_70": 0,
        "bearish_div": False,
        "bullish_div": False,
        "climax_events": ut_high_events,
        "ut_high_events": ut_high_events,
        "ut_low_events": ut_low_events,
        "dt_high_events": [],
        "dt_low_events": [],
        "maj_ut_top_events": maj_ut_top_events,
        "maj_dt_low_events": maj_dt_low_events,
        "hl_floor_events": hl_floor_events,
        "ll_ceiling_events": ll_ceiling_events,
        "active_trade_plan": active_plan,
        "series": series_data,
    }

    chart_meta = {
        "id": meta_a["id"],
        "key": f"{meta_a.get('key', meta_a['id'])} ({tf.upper()})",
        "name": f"{meta_a['name']} · {tf.upper()} Intraday",
        "type": meta_a["type"],
        "category": f"{sym_root} {tf.upper()} Intraday",
    }

    return {
        "asset": chart_meta,
        "interval": tf,
        "is_intraday": True,
        "is_ratio": False,
        "part_a": meta_a,
        "part_b": None,
        "performance": perf_a,
        "performance_a": perf_a,
        "performance_b": None,
        "bars": bars,
        "volume": volume,
        "vol_ma20": vol_ma20_data,
        "ema_spans": ema_spans,
        "sma_spans": sma_spans,
        "emas": emas_data,
        "smas": smas_data,
        "ema8": emas_data[0],
        "ema10": emas_data[1],
        "ema20": emas_data[2],
        "ema21": emas_data[3],
        "sma50": smas_data[0],
        "sma200": smas_data[1],
        "larsson": larsson_data,
        "larsson_spans": list(larsson_spans),
        "rs_line": [],
        "ep_events": [],
        "exhaustion": exhaustion_data,
        "nq_intraday": nq_rt,
        "active_trade_plan": active_plan,
        "catalyst": {},
        "context": context_a,
    }, 200


@app.route("/api/chart")
def api_chart():
    raw_symbol = request.args.get("symbol", "SPY").strip()
    compare_symbol = request.args.get("compare", "").strip()
    history_window = request.args.get("history", "2y").strip().lower()
    interval = request.args.get("interval", "1d").strip().lower()
    ema_spans = _parse_spans(request.args.get("ema_spans", ""), [8, 10, 20, 21])
    sma_spans = _parse_spans(request.args.get("sma_spans", ""), [50, 200])

    # Check if raw_symbol is already a RATIO:<A>|<B> identifier
    parsed_main = parse_asset_id(raw_symbol)
    if parsed_main["type"] == "ratio":
        part_a_id = parsed_main["num"]
        part_b_id = parsed_main["den"]
    else:
        part_a_id = parsed_main["id"]
        part_b_id = compare_symbol if compare_symbol else ""

    try:
        larsson_fastest = int(request.args.get("larsson_fastest", "32"))
    except (ValueError, TypeError):
        larsson_fastest = 32
    larsson_fastest = max(2, min(100, larsson_fastest))

    try:
        horizon_k = int(request.args.get("horizon", "8"))
    except (ValueError, TypeError):
        horizon_k = 8

    model_ver = request.args.get("model_ver", "v3").strip().lower()

    # If viewing NQ=F / MNQ=F, GC=F / MGC=F, CL=F / MCL=F, BTC=F / MBT=F, SI=F / SIL=F on an intraday interval (5m, 15m, 1h, 4h), serve intraday bars + pivot trade plans
    if not part_b_id and nq_ml_engine.is_intraday_futures_symbol(part_a_id) and interval in ("5m", "15m", "1h", "4h"):
        payload, code = _build_nq_intraday_chart_payload(
            part_a_id=part_a_id,
            interval=interval,
            history_window=history_window,
            ema_spans=ema_spans,
            sma_spans=sma_spans,
            larsson_fastest=larsson_fastest,
            horizon_k=horizon_k,
            model_ver=model_ver,
        )
        return jsonify(payload), code

    df_a, meta_a = resolve_asset_bars(part_a_id)
    if df_a is None or df_a.empty:
        return jsonify({"error": f"No historical bar data found for '{part_a_id}'"}), 404

    is_ratio = bool(part_b_id)
    df_b = pd.DataFrame()
    meta_b: Dict[str, Any] = {}
    perf_b: Optional[Dict[str, Any]] = None

    if is_ratio:
        df_b, meta_b = resolve_asset_bars(part_b_id)
        if df_b is None or df_b.empty:
            return jsonify({"error": f"No historical bar data found for denominator '{part_b_id}'"}), 404
        df_chart_full = compute_ratio_bars(df_a, df_b)
        if df_chart_full.empty:
            return jsonify({"error": f"Insufficient overlapping dates between '{part_a_id}' and '{part_b_id}'"}), 400
        perf_b = compute_series_performance(df_b, meta_b)
    else:
        df_chart_full = df_a.copy()

    perf_a = compute_series_performance(df_a, meta_a)
    chart_meta = {
        "id": f"RATIO:{meta_a['id']}|{meta_b['id']}" if is_ratio else meta_a["id"],
        "key": f"{format_asset_short_label(meta_a['id'])} ÷ {format_asset_short_label(meta_b['id'])}" if is_ratio else meta_a.get("key", meta_a["id"]),
        "name": f"Ratio: {meta_a['name']} ÷ {meta_b['name']}" if is_ratio else meta_a["name"],
        "type": "ratio" if is_ratio else meta_a["type"],
        "category": "Ratio Chart" if is_ratio else meta_a.get("category", meta_a["type"].upper()),
        "member_count": meta_a.get("member_count"),
    }
    perf_chart = compute_series_performance(df_chart_full, chart_meta) if is_ratio else perf_a

    # Compute full-series Moving Averages & Larsson Line before slicing to history window
    df_ind = indicators.add_indicators(df_chart_full)
    ema_series_list = [df_ind["close"].ewm(span=sp, adjust=False).mean() for sp in ema_spans]
    sma_series_list = [df_ind["close"].rolling(sp).mean() for sp in sma_spans]
    vol_sma20_s = df_ind["volume"].rolling(20).mean()

    if larsson_fastest == 32:
        larsson_spans = (32, 35, 50, 58)
    elif larsson_fastest <= 20:
        larsson_spans = (
            larsson_fastest,
            int(round(larsson_fastest * 1.5)),
            int(round(larsson_fastest * 2.0)),
            int(round(larsson_fastest * 2.625)),
        )
    else:
        larsson_spans = (
            larsson_fastest,
            int(round(larsson_fastest * 35.0 / 32.0)),
            int(round(larsson_fastest * 50.0 / 32.0)),
            int(round(larsson_fastest * 58.0 / 32.0)),
        )

    s1, s2, s3, s4 = larsson_spans
    e1 = scanner_core._pine_ema(df_ind["close"], s1)
    e2 = scanner_core._pine_ema(df_ind["close"], s2)
    e3 = scanner_core._pine_ema(df_ind["close"], s3)
    e4 = scanner_core._pine_ema(df_ind["close"], s4)

    bullish = (e1 >= e2) & (e2 >= e3) & (e3 >= e4)
    bearish = (e1 < e2) & (e2 < e3) & (e3 < e4)
    valid_l = e1.notna() & e2.notna() & e3.notna() & e4.notna()

    l_state = pd.Series("gray", index=df_ind.index)
    l_state[valid_l & bullish] = "yellow"
    l_state[valid_l & bearish] = "blue"

    # History window slice
    window_bars_map = {
        "3m": 65,
        "6m": 130,
        "1y": 255,
        "2y": 510,
        "5y": 1260,
        "10y": 2520,
        "max": len(df_ind),
        "full": len(df_ind),
        "all": len(df_ind),
    }
    max_bars = window_bars_map.get(history_window, 510)
    if len(df_ind) > max_bars:
        df_view = df_ind.iloc[-max_bars:]
    else:
        df_view = df_ind

    min_view_date = df_view.index[0].strftime("%Y-%m-%d")

    # Relative Strength Line vs SPY across visible window (includes live SPY developing bar when active)
    spy_bars, _ = resolve_asset_bars("SPY")
    rs_line_data = []
    if spy_bars is not None and not spy_bars.empty:
        idx_shared = df_view.index.intersection(spy_bars.index)
        if len(idx_shared) >= 10:
            sub_c = df_view.loc[idx_shared, "close"]
            spy_c = spy_bars.loc[idx_shared, "close"]
            raw_rs = sub_c / spy_c.replace(0, np.nan)
            raw_rs = raw_rs.dropna()
            if not raw_rs.empty and raw_rs.iloc[0] > 0:
                norm_rs = (raw_rs / raw_rs.iloc[0]) * 100.0
                rs_ma21 = norm_rs.ewm(span=21, adjust=False).mean()
                for t_idx in norm_rs.index:
                    t_str = t_idx.strftime("%Y-%m-%d")
                    rs_line_data.append({
                        "time": t_str,
                        "value": round(float(norm_rs.loc[t_idx]), 2),
                        "ma": round(float(rs_ma21.loc[t_idx]), 2),
                    })

    bars = []
    volume = []
    vol_ma20_data = []
    emas_data: List[List[Dict[str, Any]]] = [[], [], [], []]
    smas_data: List[List[Dict[str, Any]]] = [[], []]
    larsson_data = []

    decimals = 4 if float(df_view["close"].median()) < 2.0 else 2

    for idx, r in df_view.iterrows():
        t = idx.strftime("%Y-%m-%d")
        o = round(float(r["open"]), decimals)
        h = round(float(r["high"]), decimals)
        l = round(float(r["low"]), decimals)
        c = round(float(r["close"]), decimals)
        v = float(r["volume"]) if pd.notna(r["volume"]) else 0.0

        bars.append({"time": t, "open": o, "high": h, "low": l, "close": c})
        volume.append({
            "time": t,
            "value": round(v, 0),
            "color": "rgba(16,185,129,0.50)" if c >= o else "rgba(239,68,68,0.50)",
        })

        v_ma = vol_sma20_s.loc[idx]
        if pd.notna(v_ma):
            vol_ma20_data.append({"time": t, "value": round(float(v_ma), 0)})
        for slot_i in range(4):
            val_e = ema_series_list[slot_i].loc[idx]
            if pd.notna(val_e):
                emas_data[slot_i].append({"time": t, "value": round(float(val_e), decimals)})
        for slot_j in range(2):
            val_s = sma_series_list[slot_j].loc[idx]
            if pd.notna(val_s):
                smas_data[slot_j].append({"time": t, "value": round(float(val_s), decimals)})

        f_val = round(float(e1.loc[idx]), decimals) if pd.notna(e1.loc[idx]) else None
        s_val = round(float(e4.loc[idx]), decimals) if pd.notna(e4.loc[idx]) else None
        larsson_data.append({
            "time": t,
            "fast": f_val,
            "slow": s_val,
            "value": f_val,
            "state": str(l_state.loc[idx]),
        })

    # Strong EP events for Part A (and Part B if ratio)
    ep_events_a = get_strong_ep_events_for_asset(meta_a, min_date=min_view_date)
    context_a = get_constituents_and_context(meta_a)

    # Universal ML Climax / Exhaustion Scoring (works on ANY ticker, ETF, Sector, Theme, or Ratio)
    model_ver = request.args.get("model_ver", "v3").strip().lower()
    sym_for_b4 = meta_a.get("key") if (not is_ratio and meta_a.get("type") in ("stock", "etf")) else None
    exhaustion_data = compute_universal_exhaustion(
        df_chart_full,
        df_view,
        perf_chart.get("rs_score"),
        ep_events_a if not is_ratio else None,
        model_ver=model_ver,
        symbol=sym_for_b4,
    )

    # Always attach 15m/1h/4h Intraday Pivot & Trade Plan summary when viewing NQ=F / MNQ=F or GC=F / MGC=F (even on 1D chart)
    nq_intraday_summary = None
    active_trade_plan = None
    if not is_ratio and nq_ml_engine.is_intraday_futures_symbol(part_a_id):
        try:
            is_wl = (model_ver == "wickless") or bool(_TWS_STATUS.get("use_wickless", True))
            nq_intraday_summary = nq_ml_engine.evaluate_nq_realtime_multi_tf(
                live_bar=meta_a.get("developing_bar"),
                threshold_pct=50.0,
                horizon_k=horizon_k,
                symbol=part_a_id,
                use_wickless=is_wl,
            )
            active_trade_plan = nq_intraday_summary.get("best_trade_plan")
        except Exception:
            nq_intraday_summary = None

    # Catalyst lookup for latest EP if single stock
    latest_catalyst = {}
    if meta_a["type"] == "stock" and ep_events_a:
        try:
            latest_catalyst = ep_catalyst_enricher.get_catalyst(meta_a["key"], ep_events_a[-1]["date"]) or {}
        except Exception:
            latest_catalyst = {}

    # Volatility Contractions detection (DCLadderKernelV7)
    contractions_payload = None
    if meta_a.get("type") == "stock" and not is_ratio:
        try:
            stock_contraction = dc_contractions.scan_stock_contraction(df_a)
            df_eval = df_a.tail(300) if len(df_a) > 300 else df_a
            pivs_raw, atr_raw, dev_raw = dc_contractions.compute_dc_pivots(df_eval)
            patterns_all = dc_contractions.evaluate_contractions(df_eval, pivs_raw, atr_raw, max_age_bars=35)
            contractions_payload = {
                "active": stock_contraction,
                "patterns": [
                    {
                        "type_code": p.type_code,
                        "type_name": p.type_name,
                        "age_bars": p.age_bars,
                        "conf_date": p.conf_date,
                        "max_ratio": p.max_ratio,
                        "r_same": p.r_same,
                        "r_opp": p.r_opp,
                        "detail": p.detail,
                        "box": {"start_date": p.box_start_date, "end_date": p.box_end_date, "top": p.box_top, "bottom": p.box_bottom},
                        "is_active": p.is_active,
                        "pivots": p.pivots,
                    }
                    for p in patterns_all[:5]
                ],
                "pivots": [{"bar": p.bar, "date": p.date, "price": p.price, "is_high": p.is_high, "conf_bar": p.conf_bar} for p in pivs_raw[-30:]],
                "dev_swing": dev_raw,
            }
        except Exception as e:
            logger.warning(f"Error computing contractions in api_chart: {e}")
            contractions_payload = None

    return jsonify({
        "asset": chart_meta,
        "interval": "1d",
        "is_intraday": False,
        "is_ratio": is_ratio,
        "part_a": meta_a,
        "part_b": meta_b if is_ratio else None,
        "performance": perf_chart,
        "performance_a": perf_a,
        "performance_b": perf_b,
        "bars": bars,
        "volume": volume,
        "vol_ma20": vol_ma20_data,
        "ema_spans": ema_spans,
        "sma_spans": sma_spans,
        "emas": emas_data,
        "smas": smas_data,
        "ema8": emas_data[0],
        "ema10": emas_data[1],
        "ema20": emas_data[2],
        "ema21": emas_data[3],
        "sma50": smas_data[0],
        "sma200": smas_data[1],
        "larsson": larsson_data,
        "larsson_spans": list(larsson_spans),
        "rs_line": rs_line_data,
        "ep_events": ep_events_a,
        "exhaustion": exhaustion_data,
        "contractions": contractions_payload,
        "nq_intraday": nq_intraday_summary,
        "active_trade_plan": active_trade_plan,
        "catalyst": latest_catalyst,
        "context": context_a,
    })



def _sanitize_annotation_key(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]", "_", symbol.strip())[:100]


@app.route("/api/annotations", methods=["GET", "POST"])
def api_annotations():
    if request.method == "GET":
        sym = request.args.get("symbol", "").strip()
        if not sym:
            return jsonify({"drawings": []})
        safe_key = _sanitize_annotation_key(sym)
        fpath = ANNOTATIONS_DIR / f"wl_{safe_key}.json"
        if fpath.exists():
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    return jsonify(json.load(f))
            except Exception:
                return jsonify({"drawings": []})
        return jsonify({"drawings": []})

    data = request.get_json(force=True) or {}
    sym = (data.get("symbol") or "").strip()
    if not sym:
        return jsonify({"error": "Missing symbol"}), 400
    safe_key = _sanitize_annotation_key(sym)
    fpath = ANNOTATIONS_DIR / f"wl_{safe_key}.json"
    with open(fpath, "w", encoding="utf-8") as f:
        json.dump({"symbol": sym, "drawings": data.get("drawings", [])}, f, indent=2)
    return jsonify({"status": "ok"})


# ==============================================================================
# Real-Time TWS Developing Daily Bar Poller & ML Pivot Alert Engine
# ==============================================================================

_PIVOT_MODEL_META = [
    ("maj_ut_top", "is_near_major_ut_top", "👑 Major Top", "#fbbf24", True),
    ("maj_dt_low", "is_near_major_dt_bottom", "🚀 Major Bottom", "#10b981", False),
    ("ut_high", "is_near_local_high", "🔥 UT High", "#fb923c", True),
    ("ut_low", "is_near_uptrend_low", "💎 UT Low", "#38bdf8", False),
    ("dt_high", "is_near_downtrend_high", "🔻 DT High", "#c084fc", True),
    ("dt_low", "is_near_downtrend_low", "🟢 DT Low", "#4ade80", False),
]


def compute_tws_poll_interval(num_symbols: int, consecutive_failures: int = 0) -> float:
    """Computes safe polling cadence (in seconds) respecting Interactive Brokers TWS API pacing rules:
    - TWS enforces a 50 messages/sec ceiling and a 100 simultaneous market data lines default limit.
    - Chunking subscriptions in batches of <=45 symbols and spacing cycles by max(10s, 6s + 0.22s * N)
      guarantees we stay well under TWS pacing limits while keeping developing daily bars responsive."""
    n = max(1, int(num_symbols))
    base = max(10.0, min(60.0, 6.0 + 0.22 * n))
    if consecutive_failures > 0:
        base = min(60.0, base * (1.35 ** min(int(consecutive_failures), 4)))
    return round(float(base), 1)


def get_portfolio_watchlist_group(group_id: Optional[str] = None) -> Tuple[str, str, List[str]]:
    """Resolves the target watchlist (defaults to 'Portfolio' group, or active group) and extracts ticker symbols."""
    wl_data = load_watchlists()
    groups = wl_data.get("groups", [])
    target_grp = None
    if group_id:
        target_grp = next((g for g in groups if g.get("id") == group_id), None)
    if target_grp is None:
        target_grp = next(
            (g for g in groups if "portfolio" in str(g.get("name", "")).lower()),
            None,
        )
    if target_grp is None and groups:
        active_id = wl_data.get("active_group_id")
        target_grp = next((g for g in groups if g.get("id") == active_id), groups[0])
    if target_grp is None:
        return "", "Portfolio", []

    syms: List[str] = []
    seen: set[str] = set()
    for it in target_grp.get("items", []):
        parsed = parse_asset_id(it.get("id", ""))
        if parsed["type"] in ("stock", "etf"):
            s = parsed["key"]
            if s and s not in seen:
                seen.add(s)
                syms.append(s)
        elif parsed["type"] == "ratio":
            for leg_key in ("num", "den"):
                p_leg = parse_asset_id(parsed.get(leg_key, ""))
                if p_leg["type"] in ("stock", "etf") and p_leg["key"] not in seen:
                    seen.add(p_leg["key"])
                    syms.append(p_leg["key"])
    return str(target_grp.get("id", "")), str(target_grp.get("name", "Portfolio")), syms


def _sync_tws_watchlist_membership(group_id: Optional[str] = None) -> List[str]:
    """Synchronizes active TWS polling state whenever stocks are added/removed from the watchlist:
    - Immediately evicts removed symbols from _TWS_PORTFOLIO_DEV_BARS, _TWS_PIVOT_SCORES, _TWS_ALERTS, and _TWS_ALERTED_KEYS.
    - Updates watchlist_size and recalculates adaptive TWS pacing interval (poll_interval_sec).
    - Seeds newly added symbols from datastore and wakes the background TWS poller immediately."""
    with _TWS_LOCK:
        polled_gid = _TWS_STATUS.get("watchlist_id") or group_id
        enabled_now = bool(_TWS_POLLING_ENABLED)
        consec_fail = int(_TWS_STATUS.get("consecutive_failures", 0))

    gid, gname, symbols = get_portfolio_watchlist_group(polled_gid)
    active_set = set(symbols)
    new_interval = compute_tws_poll_interval(len(symbols), consec_fail)
    now_et_str = dt.datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S ET")

    with _TWS_LOCK:
        # 1. Evict removed symbols so stale developing bars, pivot scores, and alerts disappear immediately
        for stale_sym in [k for k in list(_TWS_PORTFOLIO_DEV_BARS.keys()) if k not in active_set]:
            _TWS_PORTFOLIO_DEV_BARS.pop(stale_sym, None)
        for stale_sym in [k for k in list(_TWS_PIVOT_SCORES.keys()) if k not in active_set]:
            _TWS_PIVOT_SCORES.pop(stale_sym, None)
        if _TWS_ALERTS:
            _TWS_ALERTS[:] = [a for a in _TWS_ALERTS if a.get("symbol") in active_set]
        if _TWS_ALERTED_KEYS:
            for ak in [k for k in list(_TWS_ALERTED_KEYS) if k[0] not in active_set]:
                _TWS_ALERTED_KEYS.discard(ak)

        missing_new = [s for s in symbols if s not in _TWS_PORTFOLIO_DEV_BARS] if enabled_now else []

    # 2. If polling is active and new symbols were added, seed their initial developing bar immediately
    seeded_bars: Dict[str, Dict[str, Any]] = {}
    for sym in missing_new:
        hist_df = datastore.load_bars(sym)
        if hist_df is not None and not hist_df.empty:
            last_r = hist_df.iloc[-1]
            prev_c = float(hist_df["close"].iloc[-2]) if len(hist_df) >= 2 else float(last_r["open"])
            c_px = float(last_r["close"])
            ret_1d = round(((c_px / prev_c) - 1.0) * 100.0, 2) if prev_c > 0 else 0.0
            seeded_bars[sym] = {
                "symbol": sym,
                "date": hist_df.index[-1].strftime("%Y-%m-%d"),
                "open": round(float(last_r["open"]), 4),
                "high": round(float(last_r["high"]), 4),
                "low": round(float(last_r["low"]), 4),
                "close": round(c_px, 4),
                "prev_close": round(prev_c, 4),
                "ret_1d": ret_1d,
                "ret_1d_pct": ret_1d,
                "volume": round(float(last_r["volume"]), 0),
                "source": "Datastore-Seed (Pending TWS Poll)",
                "updated_at": now_et_str,
                "stale": True,
            }

    with _TWS_LOCK:
        if seeded_bars:
            _TWS_PORTFOLIO_DEV_BARS.update(seeded_bars)
        _TWS_STATUS["watchlist_id"] = gid
        _TWS_STATUS["watchlist_name"] = gname
        _TWS_STATUS["watchlist_size"] = len(symbols)
        _TWS_STATUS["symbols_polled"] = len(_TWS_PORTFOLIO_DEV_BARS)
        _TWS_STATUS["poll_interval_sec"] = new_interval

    if enabled_now:
        _TWS_WAKE_EVENT.set()
    return symbols


def _get_current_us_trading_date_str() -> str:
    """Returns the current US/Eastern trading session date string (YYYY-MM-DD)."""
    now_et = dt.datetime.now(ZoneInfo("America/New_York"))
    d = now_et.date()
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d.strftime("%Y-%m-%d")


def _valid_pos_price(val: Any) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f) or f <= 0.0:
            return None
        return f
    except (ValueError, TypeError):
        return None


_TWS_UNQUALIFIED_SYMS: set[str] = set()
_TWS_NO_HIST_SYMS: set[str] = set()
_TWS_POLL_EXEC_LOCK = threading.Lock()
_TWS_CID_SEQ = 0


def _next_tws_client_id() -> int:
    global _TWS_CID_SEQ
    with _TWS_LOCK:
        _TWS_CID_SEQ = (_TWS_CID_SEQ + 1) % 60
        return 110 + _TWS_CID_SEQ


def _poll_tws_developing_bars(
    symbols: List[str],
    ports: Tuple[int, ...] = (7497, 7496, 4002, 4001),
) -> Tuple[Dict[str, Dict[str, Any]], str, Optional[int], Optional[str]]:
    """Polls Interactive Brokers TWS / IB Gateway for real-time daily OHLCV developing bars
    (including overnight IBEOS / extended-hours sessions).
    Respects TWS pacing rules (<=25 symbols per chunk, adaptive tick completion wait, and extended-hours
    historical bar fallback when overnight Level 1 quotes have not printed a trade yet)."""
    if not symbols:
        return {}, "tws", None, None

    try:
        from ib_async import ContFuture, IB, Stock
    except Exception as e:
        return {}, "tws_unavailable", None, f"ib_async import error: {e}"

    _FUT_EXCH_MAP = {
        "NQ=F": ("NQ", "CME"),
        "MNQ=F": ("MNQ", "CME"),
        "ES=F": ("ES", "CME"),
        "MES=F": ("MES", "CME"),
        "YM=F": ("YM", "CBOT"),
        "RTY=F": ("RTY", "CME"),
        "GC=F": ("GC", "COMEX"),
        "MGC=F": ("MGC", "COMEX"),
        "SI=F": ("SI", "COMEX"),
        "SIL=F": ("SIL", "COMEX"),
        "HG=F": ("HG", "COMEX"),
        "CL=F": ("CL", "NYMEX"),
        "MCL=F": ("MCL", "NYMEX"),
        "NG=F": ("NG", "NYMEX"),
        "BTC=F": ("BRR", "CME"),
        "MBT=F": ("MBT", "CME"),
        "ZB=F": ("ZB", "CBOT"),
        "ZN=F": ("ZN", "CBOT"),
    }

    def _make_ib_contract(sym_str: str) -> Optional[Any]:
        if sym_str in _FUT_EXCH_MAP:
            root, exch = _FUT_EXCH_MAP[sym_str]
            return ContFuture(root, exch)
        if "=" in sym_str or "^" in sym_str:
            return None
        return Stock(sym_str, "SMART", "USD")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    ib = IB()
    connected_port = None
    last_err = None

    try:
        for p in ports:
            try:
                cid = _next_tws_client_id()
                ib.connect("127.0.0.1", p, clientId=cid, timeout=2.8, readonly=True)
                if ib.isConnected():
                    connected_port = p
                    break
            except Exception as ce:
                last_err = f"Port {p}: {ce}"

        if not connected_port or not ib.isConnected():
            return {}, "tws_failed", None, last_err or "Could not connect to TWS (ports 7497/7496/4002/4001)"

        trading_date = _get_current_us_trading_date_str()
        out_bars: Dict[str, Dict[str, Any]] = {}

        # Filter to TWS-qualifiable symbols (equities/ETFs + supported CME/CBOT/COMEX/NYMEX futures)
        equity_symbols = [s for s in symbols if _make_ib_contract(s) is not None]

        # Qualify any contracts not yet cached (chunked at 35 symbols to respect TWS 50 msg/s pacing)
        with _TWS_LOCK:
            cached_contracts = dict(_TWS_QUALIFIED_CONTRACTS)
            known_unqualified = set(_TWS_UNQUALIFIED_SYMS)

        unqualified = [s for s in equity_symbols if s not in cached_contracts and s not in known_unqualified]
        for i in range(0, len(unqualified), 35):
            batch_syms = unqualified[i : i + 35]
            batch_contracts = [_make_ib_contract(s) for s in batch_syms]
            batch_contracts = [c for c in batch_contracts if c is not None]
            try:
                ib.qualifyContracts(*batch_contracts)
                for s, c in zip(batch_syms, batch_contracts):
                    if getattr(c, "conId", 0):
                        cached_contracts[s] = c
                    else:
                        known_unqualified.add(s)
            except Exception:
                # If one symbol in batch caused an exception, qualify individually
                for s in batch_syms:
                    try:
                        c_single = _make_ib_contract(s)
                        if c_single is not None:
                            ib.qualifyContracts(c_single)
                            if getattr(c_single, "conId", 0):
                                cached_contracts[s] = c_single
                            else:
                                known_unqualified.add(s)
                    except Exception:
                        known_unqualified.add(s)
            if i + 35 < len(unqualified):
                ib.sleep(0.25)

        with _TWS_LOCK:
            _TWS_QUALIFIED_CONTRACTS.update(cached_contracts)
            _TWS_UNQUALIFIED_SYMS.update(known_unqualified)

        try:
            ib.reqMarketDataType(3)  # Enable delayed fallback if any exchange lacks live subscription
            ib.reqMarketDataType(1)  # Prefer real-time Level 1 stream (includes overnight IBEOS)
        except Exception:
            pass

        chunk_size = 25
        for i in range(0, len(equity_symbols), chunk_size):
            chunk_syms = equity_symbols[i : i + chunk_size]
            active_Pairs: List[Tuple[str, Any, Any]] = []
            for s in chunk_syms:
                c = cached_contracts.get(s)
                if not c:
                    continue
                try:
                    t = ib.reqMktData(c, "", snapshot=False, regulatorySnapshot=False)
                    active_Pairs.append((s, c, t))
                except Exception:
                    pass

            # Wait adaptively (0.45s to 1.05s max per chunk) until contracts populate Last or Bid/Ask
            for step_idx in range(7):
                ib.sleep(0.15)
                if step_idx >= 2:
                    ready_cnt = sum(
                        1
                        for _, _, t in active_Pairs
                        if _valid_pos_price(getattr(t, "last", None))
                        or _valid_pos_price(getattr(t, "bid", None))
                        or _valid_pos_price(getattr(t, "ask", None))
                        or _valid_pos_price(getattr(t, "close", None))
                    )
                    if ready_cnt >= len(active_Pairs):
                        break

            hist_fallback_count = 0
            for s, c, t in active_Pairs:
                p_last = _valid_pos_price(getattr(t, "last", None))
                p_bid = _valid_pos_price(getattr(t, "bid", None))
                p_ask = _valid_pos_price(getattr(t, "ask", None))
                p_close_prev = _valid_pos_price(getattr(t, "close", None))
                p_open = _valid_pos_price(getattr(t, "open", None))
                p_high = _valid_pos_price(getattr(t, "high", None))
                p_low = _valid_pos_price(getattr(t, "low", None))

                mid = round(0.5 * (p_bid + p_ask), 4) if (p_bid and p_ask) else (p_bid or p_ask)
                tight_mid = None
                if p_bid and p_ask and mid and mid > 0:
                    if (p_ask - p_bid) / mid <= 0.08:
                        tight_mid = mid

                live_px = p_last or tight_mid or mid
                ext_open = None
                ext_high = None
                ext_low = None
                ext_close = None
                ext_vol = 0.0

                # Cap sequential reqHistoricalData fallback to at most 2 symbols per chunk so polling never stalls
                if not live_px and not p_close_prev and hist_fallback_count < 2 and s not in _TWS_NO_HIST_SYMS:
                    hist_fallback_count += 1
                    try:
                        hbars = ib.reqHistoricalData(
                            c,
                            endDateTime="",
                            durationStr="1 D",
                            barSizeSetting="1 hour",
                            whatToShow="TRADES",
                            useRTH=False,
                            formatDate=1,
                            timeout=1.2,
                        )
                        if hbars:
                            ext_close = _valid_pos_price(getattr(hbars[-1], "close", None))
                            # Filter strictly to post-RTH (>=16:00 ET) or current trading_date bars so prior morning RTH is excluded
                            post_bars = []
                            for b in hbars:
                                b_dt = getattr(b, "date", None)
                                b_str = str(b_dt)[:10] if b_dt is not None else ""
                                b_hr = getattr(b_dt, "hour", 16)
                                if b_str >= trading_date or b_hr >= 16:
                                    post_bars.append(b)
                            sess_bars = post_bars or [hbars[-1]]
                            ext_open = _valid_pos_price(getattr(sess_bars[0], "open", None))
                            hs = [_valid_pos_price(getattr(b, "high", None)) for b in sess_bars]
                            ls = [_valid_pos_price(getattr(b, "low", None)) for b in sess_bars]
                            hs = [x for x in hs if x is not None]
                            ls = [x for x in ls if x is not None]
                            ext_high = max(hs) if hs else ext_close
                            ext_low = min(ls) if ls else ext_close
                            ext_vol = sum(max(0.0, float(getattr(b, "volume", 0.0) or 0.0)) for b in sess_bars)
                        else:
                            _TWS_NO_HIST_SYMS.add(s)
                    except Exception:
                        _TWS_NO_HIST_SYMS.add(s)

                is_fut_sym = bool(s in _FUT_EXCH_MAP or "=" in s or nq_ml_engine.is_intraday_futures_symbol(s))
                fut_mkt_open = True
                if is_fut_sym:
                    fut_mkt_open, _ = nq_ml_engine.is_futures_market_open(s)

                if is_fut_sym:
                    # For futures, NEVER use previous day settlement (p_close_prev) as current developing price!
                    cur_px = live_px or ext_close or mid
                    if not cur_px:
                        tail_p = ROOT / "data" / "bars_15m" / f"{s}.parquet"
                        if tail_p.exists():
                            try:
                                df_t = pd.read_parquet(tail_p)
                                if not df_t.empty:
                                    cur_px = float(df_t["close"].iloc[-1])
                            except Exception:
                                pass
                else:
                    cur_px = live_px or ext_close or p_close_prev or mid

                if not cur_px:
                    continue

                has_rth_open = bool(p_open is not None)
                if is_fut_sym and not fut_mkt_open:
                    o_px = ext_open if ext_open else cur_px
                    h_px = ext_high if ext_high else cur_px
                    l_px = ext_low if ext_low else cur_px
                elif has_rth_open:
                    o_px = p_open
                    h_px = max([x for x in (p_high, o_px, cur_px) if x is not None])
                    l_px = min([x for x in (p_low, o_px, cur_px) if x is not None])
                else:
                    # Overnight / Premarket before RTH open: anchor developing candle around overnight prices
                    o_px = ext_open if (not live_px and ext_open) else cur_px
                    h_px = max([x for x in (p_high, ext_high if not live_px else None, o_px, cur_px) if x is not None])
                    l_px = min([x for x in (p_low, ext_low if not live_px else None, o_px, cur_px) if x is not None])

                raw_vol = getattr(t, "volume", None)
                vol_sh = 0.0
                if raw_vol is not None and not (isinstance(raw_vol, float) and (math.isnan(raw_vol) or math.isinf(raw_vol))) and raw_vol > 0:
                    # TWS US stock volume tick is reported in round lots (100 shares), whereas futures are reported in exact contracts (1x)
                    lot_mult = 1.0 if (s in _FUT_EXCH_MAP or "=" in s) else 100.0
                    vol_sh = float(raw_vol) * lot_mult
                elif ext_vol > 0:
                    vol_sh = float(ext_vol)

                out_bars[s] = {
                    "symbol": s,
                    "date": trading_date,
                    "open": round(float(o_px), 4),
                    "high": round(float(h_px), 4),
                    "low": round(float(l_px), 4),
                    "close": round(float(cur_px), 4),
                    "prev_close": round(float(p_close_prev), 4) if p_close_prev else None,
                    "volume": round(float(vol_sh), 0),
                    "has_rth_open": has_rth_open,
                    "is_live_tick": bool(live_px is not None and (not is_fut_sym or fut_mkt_open)),
                    "source": f"TWS:{connected_port}",
                    "updated_at": dt.datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S ET"),
                }

            for _, c, _ in active_Pairs:
                try:
                    ib.cancelMktData(c)
                except Exception:
                    pass

            if i + chunk_size < len(equity_symbols):
                ib.sleep(0.1)

        # If NQ/MNQ, GC/MGC, CL/MCL, or BTC/MBT is in the polled universe, sync live 5-minute intraday bars into 15m/1h/4h datasets
        for fut_sym, fut_pair in (
            ("NQ=F", ("NQ=F", "MNQ=F")),
            ("GC=F", ("GC=F", "MGC=F")),
            ("CL=F", ("CL=F", "MCL=F")),
            ("BTC=F", ("BTC=F", "MBT=F")),
            ("SI=F", ("SI=F", "SIL=F")),
        ):
            fut_c = cached_contracts.get(fut_pair[0]) or cached_contracts.get(fut_pair[1])
            fut_prefix = nq_ml_engine.get_futures_prefix(fut_sym)
            last_sync_ts = nq_ml_engine._LAST_INTRADAY_SYNC_TS_BY_SYM.get(fut_prefix, 0.0)
            if fut_c is not None and (time.time() - last_sync_ts) >= 25.0:
                try:
                    fut_hbars = ib.reqHistoricalData(
                        fut_c,
                        endDateTime="",
                        durationStr="1 D",
                        barSizeSetting="5 mins",
                        whatToShow="TRADES",
                        useRTH=False,
                        formatDate=2,
                        timeout=2.2,
                    )
                    if fut_hbars:
                        ny_tz = ZoneInfo("America/New_York")
                        fut_rows = []
                        for nb in fut_hbars:
                            ts = pd.Timestamp(nb.date)
                            dt_et = ts.tz_convert(ny_tz).tz_localize(None) if ts.tzinfo is not None else ts
                            fut_rows.append({
                                "datetime": dt_et,
                                "open": float(nb.open),
                                "high": float(nb.high),
                                "low": float(nb.low),
                                "close": float(nb.close),
                                "volume": max(0.0, float(getattr(nb, "volume", 0.0) or 0.0)),
                            })
                        if fut_rows:
                            df_5m_live = pd.DataFrame(fut_rows).set_index("datetime").sort_index()
                            df_5m_live = df_5m_live[~df_5m_live.index.duplicated(keep="last")]
                            fut_open_sync, _ = nq_ml_engine.is_futures_market_open(fut_sym)
                            nq_ml_engine.sync_live_nq_intraday_bars(
                                tws_5m_df=df_5m_live,
                                live_bar=(out_bars.get(fut_pair[0]) or out_bars.get(fut_pair[1])) if fut_open_sync else None,
                                persist_parquet=True,
                                symbol=fut_sym,
                            )
                except Exception:
                    pass

        return out_bars, f"TWS:{connected_port}", connected_port, None
    except Exception as e:
        return {}, "tws_error", connected_port, str(e)
    finally:
        try:
            if ib.isConnected():
                ib.disconnect()
        except Exception:
            pass
        try:
            loop.close()
        except Exception:
            pass


_TWS_FEATURE_ROW_CACHE: Dict[str, Tuple[Tuple[Any, ...], pd.DataFrame, Tuple[float, float]]] = {}


def _poll_yfinance_fallback_bars(symbols: List[str]) -> Dict[str, Dict[str, Any]]:
    """Resilient fallback (including prepost=True extended/overnight bars) when TWS is offline/unreachable
    or for non-equity Yahoo symbols (e.g. NQ=F)."""
    if not symbols or yf is None:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    trading_date = _get_current_us_trading_date_str()
    now_str = dt.datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S ET")
    try:
        data = yf.download(
            tickers=symbols,
            period="2d",
            interval="5m",
            prepost=True,
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if data is not None and not data.empty:
            for sym in symbols:
                try:
                    sub = data if len(symbols) == 1 else (data[sym] if sym in data.columns.levels[0] else pd.DataFrame())
                    if sub is None or sub.empty:
                        continue
                    sub = sub.dropna(subset=["Close"]).copy()
                    if sub.empty:
                        continue
                    last_day = sub.index[-1].strftime("%Y-%m-%d")
                    day_slice = sub[sub.index.strftime("%Y-%m-%d") == last_day]
                    if day_slice.empty:
                        day_slice = sub.tail(1)
                    o_px = float(day_slice["Open"].iloc[0])
                    h_px = float(day_slice["High"].max())
                    l_px = float(day_slice["Low"].min())
                    c_px = float(day_slice["Close"].iloc[-1])
                    v_sh = float(day_slice["Volume"].sum())
                    out[sym] = {
                        "symbol": sym,
                        "date": trading_date if last_day >= trading_date else last_day,
                        "open": round(o_px, 4),
                        "high": round(max(h_px, o_px, c_px), 4),
                        "low": round(min(l_px, o_px, c_px), 4),
                        "close": round(c_px, 4),
                        "prev_close": None,
                        "volume": round(v_sh, 0),
                        "has_rth_open": True,
                        "source": "YF-Fallback",
                        "updated_at": now_str,
                    }
                except Exception:
                    pass
    except Exception:
        pass
    return out


def execute_portfolio_tws_poll_cycle(
    group_id: Optional[str] = None,
    threshold_pct: float = 50.0,
    model_ver: str = "v4",
    simulate_tws_bars: Optional[Dict[str, Dict[str, Any]]] = None,
    threshold: Optional[float] = None,
    thresholds_by_model: Optional[Dict[str, float]] = None,
    auto_threshold: bool = False,
    use_wickless: Optional[bool] = None,
    futures_model_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Executes one complete polling cycle for the Portfolio (or specified) watchlist:
    1. Loads historical daily candles from local datastore for all watchlist symbols (plus SPY & QQQ benchmarks).
    2. Polls TWS API for real-time developing daily bars (with monotonic high/low/volume fusion
       and automatic fallback to cached/yfinance data if TWS fails).
    3. Evaluates all 6 ML Structural & Major Reversal Pivot models on the developing daily bars.
    4. Emits real-time alerts whenever any ticker crosses its per-model or vol-adaptive ML threshold."""
    if threshold is not None:
        threshold_pct = float(threshold)
    if use_wickless is None:
        if futures_model_mode:
            use_wickless = (str(futures_model_mode).lower().strip() == "wickless")
        else:
            with _TWS_LOCK:
                use_wickless = bool(_TWS_STATUS.get("use_wickless", _TWS_STATUS.get("futures_model_mode") == "wickless"))
    else:
        use_wickless = bool(use_wickless)
    t0 = time.time()
    gid, gname, symbols = get_portfolio_watchlist_group(group_id)
    if simulate_tws_bars is not None:
        symbols = list(simulate_tws_bars.keys())
    else:
        # Always include SPY and QQQ so benchmark charts and RS lines always have live developing bars
        for bench_sym in ("SPY", "QQQ"):
            if bench_sym not in symbols:
                symbols.append(bench_sym)
    interval_sec = compute_tws_poll_interval(len(symbols))
    now_et_str = dt.datetime.now(ZoneInfo("America/New_York")).strftime("%H:%M:%S ET")
    trading_date = _get_current_us_trading_date_str()

    with _TWS_LOCK:
        prev_dev_bars = dict(_TWS_PORTFOLIO_DEV_BARS)

    if simulate_tws_bars is not None:
        polled_bars = dict(simulate_tws_bars)
        source_str = "TWS:Simulated"
        conn_port = 7497
        tws_err = None
    else:
        with _TWS_POLL_EXEC_LOCK:
            polled_bars, source_str, conn_port, tws_err = _poll_tws_developing_bars(symbols)
        # Only call yfinance fallback when TWS is offline or for symbols that have no TWS quote AND no prior bar
        missing_syms = [
            s for s in symbols
            if s not in polled_bars and (conn_port is None or s not in prev_dev_bars)
        ]
        if missing_syms and conn_port is None:
            yf_bars = _poll_yfinance_fallback_bars(missing_syms)
            for s, yb in yf_bars.items():
                polled_bars[s] = yb
            if not conn_port and yf_bars:
                source_str = "YF-Fallback (TWS Offline)"

    # Fuse historical daily candles + monotonic developing daily bar for each symbol
    feature_rows: List[pd.DataFrame] = []
    row_symbols: List[str] = []
    row_vol_meta: List[Tuple[float, float]] = []
    updated_dev_bars: Dict[str, Dict[str, Any]] = {}

    for sym in symbols:
        hist_df = datastore.load_bars(sym)
        if hist_df is None or hist_df.empty or len(hist_df) < 60:
            continue

        last_hist_date = hist_df.index[-1].strftime("%Y-%m-%d")
        prev_bar_close = float(hist_df["close"].iloc[-1])
        fresh = polled_bars.get(sym)
        prior_dev = prev_dev_bars.get(sym)

        # Never allow a stale fallback bar (with date < prior_dev["date"]) to overwrite a newer TWS developing bar
        if (
            fresh
            and prior_dev
            and str(fresh.get("source", "")).startswith("YF")
            and str(prior_dev.get("date", "")) > str(fresh.get("date", ""))
        ):
            fresh = None

        if fresh and fresh.get("close", 0.0) > 0:
            b_date = str(fresh.get("date") or trading_date)
            # If b_date matches last_hist_date, prior close is hist_df.iloc[-2]
            if b_date == last_hist_date and len(hist_df) >= 2:
                prev_bar_close = float(hist_df["close"].iloc[-2])
            elif fresh.get("prev_close") and float(fresh["prev_close"]) > 0:
                prev_bar_close = float(fresh["prev_close"])

            o_px = float(fresh["open"])
            h_px = float(fresh["high"])
            l_px = float(fresh["low"])
            c_px = float(fresh["close"])
            v_sh = float(fresh.get("volume", 0.0))
            has_rth_open = bool(fresh.get("has_rth_open", True))

            # Monotonic high/low/volume preservation across same trading session
            if prior_dev and prior_dev.get("date") == b_date:
                prior_open = float(prior_dev.get("open", o_px))
                prior_prev_c = float(prior_dev.get("prev_close", prev_bar_close) or prev_bar_close)
                # Preserve overnight session open across ticks unless RTH open arrived or prior_open was anchored to prev_close
                if not has_rth_open and abs(prior_open - prior_prev_c) > 1e-4:
                    o_px = prior_open
                if has_rth_open or abs(prior_open - prior_prev_c) > 1e-4:
                    h_px = max(h_px, float(prior_dev.get("high", h_px)), c_px, o_px)
                    l_px = min(l_px, float(prior_dev.get("low", l_px)), c_px, o_px)
                else:
                    h_px = max(h_px, c_px, o_px)
                    l_px = min(l_px, c_px, o_px)
                prior_vol = float(prior_dev.get("volume", 0.0))
                if sym in ("NQ=F", "MNQ=F", "NQ", "MNQ") and prior_vol > 5_000_000.0:
                    prior_vol = 0.0
                v_sh = max(v_sh, prior_vol)
            if v_sh <= 0.0:
                # Estimate volume from recent 20d median if TWS tick volume is still warming up
                v_sh = float(hist_df["volume"].tail(20).median()) * 0.5

            ret_1d = round(((c_px / prev_bar_close) - 1.0) * 100.0, 2) if prev_bar_close > 0 else 0.0
            dev_entry = {
                "symbol": sym,
                "date": b_date,
                "open": round(o_px, 4),
                "high": round(h_px, 4),
                "low": round(l_px, 4),
                "close": round(c_px, 4),
                "prev_close": round(prev_bar_close, 4),
                "ret_1d": ret_1d,
                "ret_1d_pct": ret_1d,
                "volume": round(v_sh, 0),
                "has_rth_open": has_rth_open,
                "is_intraday_bar": bool(fresh.get("is_intraday_bar") or simulate_tws_bars is not None),
                "source": fresh.get("source", source_str),
                "updated_at": fresh.get("updated_at", now_et_str),
                "stale": False,
            }
        elif prior_dev and prior_dev.get("close", 0.0) > 0:
            # Keep prior developing bar if single poll missed this symbol
            dev_entry = dict(prior_dev)
            dev_entry["stale"] = True
        else:
            # Fallback to latest datastore daily candle so Portfolio table is always populated
            last_r = hist_df.iloc[-1]
            prev_c = float(hist_df["close"].iloc[-2]) if len(hist_df) >= 2 else float(last_r["open"])
            c_px = float(last_r["close"])
            ret_1d = round(((c_px / prev_c) - 1.0) * 100.0, 2) if prev_c > 0 else 0.0
            dev_entry = {
                "symbol": sym,
                "date": last_hist_date,
                "open": round(float(last_r["open"]), 4),
                "high": round(float(last_r["high"]), 4),
                "low": round(float(last_r["low"]), 4),
                "close": round(c_px, 4),
                "prev_close": round(prev_c, 4),
                "ret_1d": ret_1d,
                "ret_1d_pct": ret_1d,
                "volume": round(float(last_r["volume"]), 0),
                "source": "Datastore-EOD",
                "updated_at": now_et_str,
                "stale": True,
            }

        updated_dev_bars[sym] = dev_entry

        # Check per-symbol feature row cache first so unchanged bars skip 260-row feature extraction
        f_sig = (
            str(dev_entry["date"]),
            round(float(dev_entry["open"]), 3),
            round(float(dev_entry["high"]), 3),
            round(float(dev_entry["low"]), 3),
            round(float(dev_entry["close"]), 3),
        )
        cached_feat_item = _TWS_FEATURE_ROW_CACHE.get(sym) if simulate_tws_bars is None else None
        if cached_feat_item is not None and cached_feat_item[0] == f_sig:
            feature_rows.append(cached_feat_item[1])
            row_symbols.append(sym)
            row_vol_meta.append(cached_feat_item[2])
            continue

        # Construct 260-bar tail + developing bar for fast causal 6-model feature extraction
        dev_ts = pd.Timestamp(dev_entry["date"])
        live_row = pd.DataFrame(
            [
                {
                    "open": float(dev_entry["open"]),
                    "high": float(dev_entry["high"]),
                    "low": float(dev_entry["low"]),
                    "close": float(dev_entry["close"]),
                    "volume": float(dev_entry["volume"]),
                }
            ],
            index=[dev_ts],
        )
        base_slice = hist_df[~hist_df.index.isin([dev_ts])].tail(260)
        df_fused = pd.concat([base_slice, live_row]).sort_index()
        try:
            b_feat = tap.compute_all_pivot_features(df_fused, symbol=None)
            last_feat = b_feat.iloc[[-1]].copy()
            rng_s = (df_fused["high"] - df_fused["low"]) / df_fused["close"].replace(0, np.nan)
            s_adr_pct = round(float((rng_s.tail(20).mean() or 0.035) * 100.0), 2)
            a14 = float(rng_s.tail(14).mean() or 0.035)
            a50 = float(rng_s.tail(50).mean() or a14)
            s_atr_ratio = round(a14 / a50, 2) if a50 > 0 else 1.0
            if simulate_tws_bars is None:
                _TWS_FEATURE_ROW_CACHE[sym] = (f_sig, last_feat, (s_adr_pct, s_atr_ratio))
            feature_rows.append(last_feat)
            row_symbols.append(sym)
            row_vol_meta.append((s_adr_pct, s_atr_ratio))
        except Exception:
            pass

    # Batch-score all 6 ML Pivot models across all developing bars in ~0.12s
    models = get_all_pivot_models(model_ver)
    new_pivot_scores: Dict[str, Dict[str, Any]] = {}
    new_alerts_this_cycle: List[Dict[str, Any]] = []

    if feature_rows and models:
        batch_df = pd.concat(feature_rows, ignore_index=True)
        score_arrays: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for m_key, mask_col, _, _, _ in _PIVOT_MODEL_META:
            if m_key in models:
                p_dual, p_ex, p_fb = tap.score_dual_model_on_features(batch_df, models[m_key], mask_col)
                score_arrays[m_key] = (p_dual * 100.0, p_ex * 100.0, p_fb * 100.0)
            else:
                z = np.zeros(len(batch_df))
                score_arrays[m_key] = (z, z, z)

        for idx_r, sym in enumerate(row_symbols):
            dev_b = updated_dev_bars[sym]
            s_adr_pct, s_atr_ratio = row_vol_meta[idx_r]
            if auto_threshold:
                sym_thr_map = compute_vol_adaptive_thresholds(s_adr_pct, s_atr_ratio)
            elif thresholds_by_model:
                sym_thr_map = {
                    mk: float(thresholds_by_model.get(mk, threshold_pct))
                    for mk, *_ in _PIVOT_MODEL_META
                }
            else:
                sym_thr_map = {mk: float(threshold_pct) for mk, *_ in _PIVOT_MODEL_META}

            is_ut = bool(batch_df["is_primary_uptrend"].iloc[idx_r])
            scores_sym: Dict[str, float] = {}
            best_prob = 0.0
            best_meta = _PIVOT_MODEL_META[2]
            best_trig_prob = -1.0
            best_trig_meta = None

            for meta_entry in _PIVOT_MODEL_META:
                m_key, _, m_label, m_color, is_hi = meta_entry
                val_pct = round(float(score_arrays[m_key][0][idx_r]), 1)
                scores_sym[m_key] = val_pct
                if val_pct > best_prob:
                    best_prob = val_pct
                    best_meta = meta_entry
                if val_pct >= sym_thr_map.get(m_key, threshold_pct) and val_pct > best_trig_prob:
                    best_trig_prob = val_pct
                    best_trig_meta = meta_entry

            chosen_meta = best_trig_meta if best_trig_meta is not None else best_meta
            m_key, _, m_label, m_color, is_hi = chosen_meta
            chosen_prob = scores_sym.get(m_key, best_prob)
            at_ex_pct = round(float(score_arrays[m_key][1][idx_r]), 1)
            fb_pct = round(float(score_arrays[m_key][2][idx_r]), 1)
            is_triggered = best_trig_meta is not None

            piv_info = {
                "symbol": sym,
                "date": dev_b["date"],
                "regime": "UT" if is_ut else "DT",
                "adr_pct": s_adr_pct,
                "atr_ratio": s_atr_ratio,
                "auto_threshold": bool(auto_threshold),
                "thresholds": sym_thr_map,
                "scores": scores_sym,
                "top_model": m_key,
                "top_pivot_type": m_key,
                "top_label": m_label,
                "top_pivot_label": m_label,
                "top_color": m_color,
                "top_prob_pct": chosen_prob,
                "top_threshold_pct": sym_thr_map.get(m_key, threshold_pct),
                "at_extreme_pct": at_ex_pct,
                "full_bar_pct": fb_pct,
                "is_high_pivot": is_hi,
                "Triggered": bool(is_triggered),
                "has_pivot": bool(is_triggered),
            }
            new_pivot_scores[sym] = piv_info

            # Check for any model crossing its specific threshold on today's developing bar
            is_stale_bar = bool(dev_b.get("stale", False)) and (simulate_tws_bars is None)
            if not is_stale_bar:
                for meta_entry in _PIVOT_MODEL_META:
                    mk, _, mlbl, mcol, m_is_hi = meta_entry
                    p_val = scores_sym.get(mk, 0.0)
                    mk_thr = float(sym_thr_map.get(mk, threshold_pct))
                    if p_val >= mk_thr:
                        alert_key = (sym, dev_b["date"], mk)
                        with _TWS_LOCK:
                            already_fired = alert_key in _TWS_ALERTED_KEYS
                            if not already_fired:
                                _TWS_ALERTED_KEYS.add(alert_key)
                        if not already_fired:
                            extreme_px = dev_b["high"] if m_is_hi else dev_b["low"]
                            thr_tag = f"{mk_thr:.0f}% Auto-Vol" if auto_threshold else f"{mk_thr:.0f}%"
                            mk_at_ex = round(float(score_arrays[mk][1][idx_r]), 1)
                            alert_obj = {
                                "id": f"{sym}_{dev_b['date']}_{mk}_{int(time.time()*1000)}",
                                "symbol": sym,
                                "date": dev_b["date"],
                                "bar_time": f"{dev_b['date']} {now_et_str}",
                                "time_et": now_et_str,
                                "timeframe": "1D",
                                "timeframe_label": "1D",
                                "model_key": mk,
                                "pivot_type": mk,
                                "model_label": mlbl,
                                "pivot_label": mlbl,
                                "color": mcol,
                                "is_high_pivot": m_is_hi,
                                "direction": "SHORT" if m_is_hi else "LONG",
                                "prob_pct": p_val,
                                "at_extreme_pct": mk_at_ex,
                                "threshold_pct": mk_thr,
                                "auto_threshold": bool(auto_threshold),
                                "adr_pct": s_adr_pct,
                                "current_price": dev_b["close"],
                                "extreme_price": extreme_px,
                                "bar_price": extreme_px,
                                "open": dev_b["open"],
                                "high": dev_b["high"],
                                "low": dev_b["low"],
                                "ret_1d": dev_b["ret_1d"],
                                "source": dev_b["source"],
                                "model_ver": model_ver,
                                "message": (
                                    f"🚨 [{dev_b['date']} {now_et_str}] {sym} Real-Time {mlbl} Detected ({p_val:.1f}% ≥ {thr_tag}) "
                                    f"| Developing {'High' if m_is_hi else 'Low'}: ${extreme_px:.2f} | Last: ${dev_b['close']:.2f} ({dev_b['ret_1d']:+.1f}%)"
                                ),
                            }
                            new_alerts_this_cycle.append(alert_obj)

            # For NQ=F / MNQ=F and GC=F / MGC=F: evaluate 15m, 1h, and 4h intraday pivot models & emit trade-plan alerts
            if nq_ml_engine.is_intraday_futures_symbol(sym):
                try:
                    nq_rt = nq_ml_engine.evaluate_nq_realtime_multi_tf(
                        live_bar=dev_b,
                        threshold_pct=float(threshold_pct),
                        horizon_k=8,
                        symbol=sym,
                        use_wickless=bool(use_wickless),
                        enforce_market_hours=(simulate_tws_bars is None),
                    )
                    piv_info["nq_intraday"] = nq_rt
                    best_nq_plan = nq_rt.get("best_trade_plan")
                    if best_nq_plan:
                        piv_info["nq_trade_plan"] = best_nq_plan
                        if float(best_nq_plan.get("prob_pct", 0.0)) >= float(threshold_pct):
                            piv_info["has_nq_intraday_pivot"] = True
                            if not piv_info["has_pivot"] or float(best_nq_plan["prob_pct"]) > float(piv_info["top_prob_pct"]):
                                piv_info["top_prob_pct"] = float(best_nq_plan["prob_pct"])
                                piv_info["top_pivot_label"] = best_nq_plan["action_title"]
                                piv_info["top_label"] = best_nq_plan["action_title"]
                                piv_info["Triggered"] = True
                                piv_info["has_pivot"] = True

                    fut_mkt_open_al, _ = nq_ml_engine.is_futures_market_open(sym)
                    is_live_fut = (fut_mkt_open_al or simulate_tws_bars is not None) and not (bool(dev_b.get("stale", False)) and simulate_tws_bars is None)
                    if is_live_fut:
                        for nq_al in nq_rt.get("alerts", []):
                            if not nq_al.get("is_live_bar_triggered", False):
                                continue
                            nq_ak = (sym, str(nq_al.get("bar_time", dev_b["date"])), str(nq_al.get("model_key", "")))
                            with _TWS_LOCK:
                                already_fired_nq = nq_ak in _TWS_ALERTED_KEYS
                                if not already_fired_nq:
                                    _TWS_ALERTED_KEYS.add(nq_ak)
                            if not already_fired_nq:
                                nq_alert_obj = dict(nq_al)
                                nq_alert_obj["id"] = f"{sym}_{nq_al.get('timeframe')}_{nq_al.get('direction')}_{int(time.time()*1000)}"
                                nq_alert_obj["date"] = dev_b["date"]
                                nq_alert_obj["bar_time"] = str(nq_al.get("bar_time") or f"{dev_b['date']} {now_et_str}")
                                nq_alert_obj["time_et"] = now_et_str
                                nq_alert_obj["open"] = dev_b["open"]
                                nq_alert_obj["high"] = dev_b["high"]
                                nq_alert_obj["low"] = dev_b["low"]
                                nq_alert_obj["ret_1d"] = dev_b["ret_1d"]
                                nq_alert_obj["source"] = dev_b["source"]
                                new_alerts_this_cycle.append(nq_alert_obj)
                                if nq_al.get("is_wickless"):
                                    tp = nq_al.get("trade_plan") or {}
                                    log_futures_wickless_detection({
                                        "symbol": sym,
                                        "interval": nq_al.get("timeframe", "15m"),
                                        "pivot_type": "WL High" if nq_al.get("is_high_pivot") else "WL Low",
                                        "direction": nq_al.get("direction", "SHORT"),
                                        "exact_detection_level": nq_al.get("trigger_price", nq_al.get("extreme_price", nq_al.get("entry_price"))),
                                        "touch_time_et": nq_al.get("time_et", now_et_str),
                                        "bar_time": nq_alert_obj["bar_time"],
                                        "prob_pct": nq_al.get("prob_pct", 0.0),
                                        "threshold_pct": threshold_pct,
                                        "current_price": dev_b.get("close"),
                                        "mfe_pts": tp.get("mfe_pts", tp.get("pred_mfe_pts")),
                                        "mae_pts": tp.get("mae_pts", tp.get("pred_mae_pts")),
                                        "source": "TWS Realtime Engine" if simulate_tws_bars is None else "UnitTest Simulated Detection",
                                    })
                except Exception:
                    pass

    duration_s = round(time.time() - t0, 2)
    active_set = set(symbols)
    with _TWS_LOCK:
        if simulate_tws_bars is None:
            for stale_sym in [k for k in list(_TWS_PORTFOLIO_DEV_BARS.keys()) if k not in active_set]:
                _TWS_PORTFOLIO_DEV_BARS.pop(stale_sym, None)
            for stale_sym in [k for k in list(_TWS_PIVOT_SCORES.keys()) if k not in active_set]:
                _TWS_PIVOT_SCORES.pop(stale_sym, None)
            if _TWS_ALERTS:
                _TWS_ALERTS[:] = [a for a in _TWS_ALERTS if a.get("symbol") in active_set]
            if _TWS_ALERTED_KEYS:
                for ak in [k for k in list(_TWS_ALERTED_KEYS) if k[0] not in active_set]:
                    _TWS_ALERTED_KEYS.discard(ak)

        _TWS_PORTFOLIO_DEV_BARS.update(updated_dev_bars)
        _TWS_PIVOT_SCORES.update(new_pivot_scores)
        if new_alerts_this_cycle:
            # Replace any older NQ intraday alert on the same (symbol, timeframe) so superseded opposite alerts don't linger
            new_nq_tfs = {
                (a.get("symbol"), a.get("timeframe"))
                for a in new_alerts_this_cycle
                if a.get("is_nq_intraday") and a.get("timeframe")
            }
            if new_nq_tfs and _TWS_ALERTS:
                _TWS_ALERTS[:] = [
                    a for a in _TWS_ALERTS
                    if not (a.get("is_nq_intraday") and (a.get("symbol"), a.get("timeframe")) in new_nq_tfs)
                ]
            _TWS_ALERTS.extend(new_alerts_this_cycle)
            if len(_TWS_ALERTS) > 100:
                del _TWS_ALERTS[:-100]

        is_conn = conn_port is not None
        if is_conn:
            _TWS_STATUS["consecutive_failures"] = 0
            _TWS_STATUS["last_error"] = None
        else:
            _TWS_STATUS["consecutive_failures"] = int(_TWS_STATUS.get("consecutive_failures", 0)) + 1
            _TWS_STATUS["last_error"] = tws_err

        _TWS_STATUS.update(
            {
                "connected": is_conn,
                "tws_connected": is_conn,
                "source": source_str,
                "port": conn_port or _TWS_STATUS.get("port", 7497),
                "tws_port": conn_port or _TWS_STATUS.get("port", 7497),
                "watchlist_id": gid,
                "watchlist_name": gname,
                "watchlist_size": len(symbols),
                "symbols_polled": len(updated_dev_bars),
                "poll_interval_sec": interval_sec,
                "last_poll_ts": time.time(),
                "last_poll_time_et": now_et_str,
                "last_poll_iso": now_et_str,
                "last_duration_s": duration_s,
                "trading_date": trading_date,
                "auto_threshold": bool(auto_threshold),
                "thresholds_by_model": dict(thresholds_by_model) if thresholds_by_model else None,
                "use_wickless": bool(use_wickless),
                "futures_model_mode": "wickless" if use_wickless else "current",
            }
        )
        enabled_now = bool(_TWS_POLLING_ENABLED)

    return {
        "enabled": enabled_now,
        "status": dict(_TWS_STATUS),
        "developing_bars": updated_dev_bars,
        "pivot_scores": new_pivot_scores,
        "new_alerts": new_alerts_this_cycle,
        "alerts": list(_TWS_ALERTS[-30:]),
    }


def _tws_background_poller_loop() -> None:
    """Background daemon thread that polls TWS at the adaptive interval whenever _TWS_POLLING_ENABLED is True."""
    while True:
        with _TWS_LOCK:
            enabled = _TWS_POLLING_ENABLED
            gid = _TWS_STATUS.get("watchlist_id")
            thr = float(_TWS_STATUS.get("threshold_pct", 50.0))
            mver = str(_TWS_STATUS.get("model_ver", "v4"))
            thr_map = _TWS_STATUS.get("thresholds_by_model")
            auto_thr = bool(_TWS_STATUS.get("auto_threshold", False))
            use_wl = bool(_TWS_STATUS.get("use_wickless", True))
            fut_mode = str(_TWS_STATUS.get("futures_model_mode", "wickless"))
        if not enabled:
            _TWS_WAKE_EVENT.wait(timeout=2.0)
            _TWS_WAKE_EVENT.clear()
            continue

        try:
            res = execute_portfolio_tws_poll_cycle(
                group_id=gid,
                threshold_pct=thr,
                model_ver=mver,
                thresholds_by_model=thr_map,
                auto_threshold=auto_thr,
                use_wickless=use_wl,
                futures_model_mode=fut_mode,
            )
            wait_s = compute_tws_poll_interval(
                int(res["status"].get("watchlist_size", 28)),
                int(res["status"].get("consecutive_failures", 0)),
            )
        except Exception as e:
            with _TWS_LOCK:
                _TWS_STATUS["last_error"] = str(e)
            wait_s = 15.0

        _TWS_WAKE_EVENT.wait(timeout=wait_s)
        _TWS_WAKE_EVENT.clear()


def _ensure_tws_thread_started() -> None:
    global _TWS_THREAD
    if _TWS_THREAD is None or not _TWS_THREAD.is_alive():
        _TWS_THREAD = threading.Thread(target=_tws_background_poller_loop, name="tws_portfolio_poller", daemon=True)
        _TWS_THREAD.start()


@app.route("/api/tws_live_poll", methods=["GET", "POST"])
def api_tws_live_poll():
    """GET returns current live TWS developing bars, 6-model ML pivot scores, and active alerts.
    POST toggles polling on/off, triggers an immediate poll cycle, or clears alerts."""
    global _TWS_POLLING_ENABLED
    if request.method == "POST":
        body = request.get_json(force=True) or {}
        action = body.get("action", "toggle")
        group_id = body.get("group_id")
        thr = float(body.get("threshold", body.get("threshold_pct", 50.0)))
        model_ver = str(body.get("model_ver", "v4")).lower()
        raw_thr_map = body.get("thresholds_by_model")
        thr_map: Optional[Dict[str, float]] = None
        if isinstance(raw_thr_map, dict) and raw_thr_map:
            thr_map = {str(k): float(v) for k, v in raw_thr_map.items() if v is not None}
        auto_thr = bool(body.get("auto_threshold", False))
        fut_mode = body.get("futures_model_mode")
        use_wl = body.get("use_wickless")
        if fut_mode is not None:
            fut_mode = str(fut_mode).lower().strip()
            use_wl = (fut_mode == "wickless")
        elif use_wl is not None:
            use_wl = bool(use_wl)
            fut_mode = "wickless" if use_wl else "current"

        if action == "clear_alerts":
            with _TWS_LOCK:
                _TWS_ALERTS.clear()
                if body.get("reset_keys"):
                    _TWS_ALERTED_KEYS.clear()
                en_flag = bool(_TWS_POLLING_ENABLED)
                st_copy = dict(_TWS_STATUS)
                b_copy = dict(_TWS_PORTFOLIO_DEV_BARS)
                s_copy = dict(_TWS_PIVOT_SCORES)
            return jsonify(
                {
                    "enabled": en_flag,
                    "status": st_copy,
                    "developing_bars": b_copy,
                    "pivot_scores": s_copy,
                    "alerts": [],
                }
            )

        if action in ("toggle", "set"):
            enabled = bool(body.get("enabled", _TWS_POLLING_ENABLED if action == "set" else not _TWS_POLLING_ENABLED))
            with _TWS_LOCK:
                _TWS_POLLING_ENABLED = enabled
                _TWS_STATUS["enabled"] = enabled
                _TWS_STATUS["threshold_pct"] = thr
                _TWS_STATUS["model_ver"] = model_ver
                _TWS_STATUS["thresholds_by_model"] = thr_map
                _TWS_STATUS["auto_threshold"] = auto_thr
                if use_wl is not None:
                    _TWS_STATUS["use_wickless"] = use_wl
                    _TWS_STATUS["futures_model_mode"] = fut_mode
                if group_id:
                    _TWS_STATUS["watchlist_id"] = group_id
                if not enabled:
                    _TWS_STATUS["source"] = "off"
                    _TWS_STATUS["connected"] = False
                    _TWS_STATUS["tws_connected"] = False

            if action == "set":
                _TWS_WAKE_EVENT.set()
                with _TWS_LOCK:
                    return jsonify({
                        "enabled": bool(_TWS_POLLING_ENABLED),
                        "status": dict(_TWS_STATUS),
                        "developing_bars": dict(_TWS_PORTFOLIO_DEV_BARS),
                        "pivot_scores": dict(_TWS_PIVOT_SCORES),
                        "alerts": list(_TWS_ALERTS[-30:]),
                    })

            if enabled:
                _ensure_tws_thread_started()
                if not _TWS_POLL_EXEC_LOCK.locked():
                    cycle_res = execute_portfolio_tws_poll_cycle(
                        group_id=group_id,
                        threshold_pct=thr,
                        model_ver=model_ver,
                        thresholds_by_model=thr_map,
                        auto_threshold=auto_thr,
                        use_wickless=use_wl,
                        futures_model_mode=fut_mode,
                    )
                    return jsonify(cycle_res)
                else:
                    _sync_tws_watchlist_membership(group_id)
                    _TWS_WAKE_EVENT.set()
            else:
                _TWS_WAKE_EVENT.set()

        elif action == "poll_now":
            with _TWS_LOCK:
                _TWS_STATUS["threshold_pct"] = thr
                _TWS_STATUS["model_ver"] = model_ver
                _TWS_STATUS["thresholds_by_model"] = thr_map
                _TWS_STATUS["auto_threshold"] = auto_thr
                if use_wl is not None:
                    _TWS_STATUS["use_wickless"] = use_wl
                    _TWS_STATUS["futures_model_mode"] = fut_mode
                if group_id:
                    _TWS_STATUS["watchlist_id"] = group_id
            if not _TWS_POLL_EXEC_LOCK.locked():
                cycle_res = execute_portfolio_tws_poll_cycle(
                    group_id=group_id,
                    threshold_pct=thr,
                    model_ver=model_ver,
                    thresholds_by_model=thr_map,
                    auto_threshold=auto_thr,
                    use_wickless=use_wl,
                    futures_model_mode=fut_mode,
                )
                return jsonify(cycle_res)
            else:
                _TWS_WAKE_EVENT.set()

    with _TWS_LOCK:
        enabled_copy = bool(_TWS_POLLING_ENABLED)
        status_copy = dict(_TWS_STATUS)
        bars_copy = dict(_TWS_PORTFOLIO_DEV_BARS)
        scores_copy = dict(_TWS_PIVOT_SCORES)
        alerts_copy = list(_TWS_ALERTS[-30:])

    return jsonify(
        {
            "enabled": enabled_copy,
            "status": status_copy,
            "developing_bars": bars_copy,
            "pivot_scores": scores_copy,
            "alerts": alerts_copy,
        }
    )


@app.route("/api/nq_auto_trader", methods=["GET", "POST"])
def api_nq_auto_trader():
    """Auto-trader execution is disabled and removed from the 8789 app."""
    return jsonify({
        "ok": True,
        "status": {
            "enabled": False,
            "live_mode": False,
            "message": "Auto trader removed from 8789 app",
            "live_net_pos": 0,
            "mgc_live_net_pos": 0,
        },
    })


@app.route("/api/chart_settings", methods=["GET", "POST"])
def api_chart_settings():
    """GET returns persistent chart settings; POST saves updated settings."""
    if request.method == "POST":
        body = request.get_json(force=True) or {}
        saved = save_watchlist_chart_settings(body)
        return jsonify({"ok": True, "settings": saved})
    return jsonify({"ok": True, "settings": load_watchlist_chart_settings()})


@app.route("/api/record_futures_wickless_detection", methods=["POST"])
def api_record_futures_wickless_detection():
    """Documents an exact real-time wickless pivot detection to file with exact timestamps and price level."""
    body = request.get_json(force=True) or {}
    res = log_futures_wickless_detection(body)
    return jsonify(res)


@app.route("/api/futures_wickless_detections", methods=["GET"])
def api_futures_wickless_detections():
    """Returns recently documented real-time futures wickless pivot detections from data/futures_wickless_pivot_detections.csv."""
    limit = int(request.args.get("limit", 100))
    detections: List[Dict[str, Any]] = []
    target_csv, target_txt = _get_active_wickless_paths()
    if target_csv.exists():
        try:
            with open(target_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # In production view, strictly filter out any test rows
                    if not _is_test_environment() and "unittest" in str(row.get("source", "")).lower():
                        continue
                    detections.append(dict(row))
        except Exception as e:
            logger.warning(f"Could not read futures wickless detections CSV: {e}")
    return jsonify({
        "status": "ok",
        "file_csv": str(target_csv),
        "file_log": str(target_txt),
        "total_count": len(detections),
        "detections": list(reversed(detections[-limit:])),
    })




# ==============================================================================
# HTML / CSS / JS Frontend Workspace
# ==============================================================================

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>EP Universal Chart Viewer, Ratio Analyzer & Watchlist Studio</title>
<script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
<script>window.SERVER_CHART_SETTINGS = __INITIAL_SETTINGS_PLACEHOLDER__;</script>
<style>
  :root {
    --bg: #080b11;
    --panel: #0e131d;
    --panel-alt: #131a27;
    --border: #1e293b;
    --text: #e2e8f0;
    --muted: #64748b;
    --accent: #38bdf8;
    --green: #10b981;
    --red: #ef4444;
    --amber: #f59e0b;
    --purple: #a855f7;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    font-size: 12px;
  }

  /* Top Navigation & Ratio Bar */
  .top-header {
    background: linear-gradient(90deg, #0b101b 0%, #111a2e 100%);
    border-bottom: 1px solid var(--border);
    padding: 8px 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-shrink: 0;
  }
  .brand-block {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .brand-title {
    font-size: 14px;
    font-weight: 800;
    letter-spacing: 0.4px;
    color: #fff;
    display: flex;
    align-items: center;
    gap: 7px;
  }
  .brand-badge {
    background: rgba(56, 189, 248, 0.15);
    color: var(--accent);
    border: 1px solid rgba(56, 189, 248, 0.35);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    font-weight: 700;
  }

  /* Universal Asset & Ratio Selector Bar */
  .asset-bar {
    display: flex;
    align-items: center;
    gap: 8px;
    flex: 1;
    max-width: 820px;
    background: #0a0f18;
    border: 1px solid #1e293b;
    padding: 4px 8px;
    border-radius: 7px;
  }
  .part-pill {
    display: flex;
    align-items: center;
    gap: 6px;
    background: #131c2e;
    border: 1px solid #28364f;
    padding: 5px 10px;
    border-radius: 5px;
    cursor: pointer;
    min-width: 170px;
    transition: all 0.15s;
  }
  .part-pill:hover {
    border-color: var(--accent);
    background: #17233b;
  }
  .part-pill .lbl {
    font-size: 9px;
    font-weight: 700;
    text-transform: uppercase;
    color: var(--muted);
    background: #0b101b;
    padding: 1px 4px;
    border-radius: 3px;
  }
  .part-pill .sym {
    font-weight: 800;
    color: #fff;
    font-size: 12px;
  }
  .part-pill .nm {
    color: #94a3b8;
    font-size: 11px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    max-width: 130px;
  }

  .btn {
    background: #162032;
    color: #cbd5e1;
    border: 1px solid #26354d;
    padding: 5px 10px;
    border-radius: 5px;
    font-size: 11px;
    font-weight: 600;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
    transition: all 0.15s;
    white-space: nowrap;
  }
  .btn:hover {
    background: #1e2c45;
    color: #fff;
    border-color: #38bdf8;
  }
  .btn.active {
    background: rgba(56, 189, 248, 0.2);
    color: #38bdf8;
    border-color: #38bdf8;
  }
  .btn-emerald {
    background: rgba(16, 185, 129, 0.15);
    color: #34d399;
    border-color: rgba(16, 185, 129, 0.4);
  }
  .btn-emerald:hover {
    background: rgba(16, 185, 129, 0.28);
    border-color: #10b981;
  }
  .btn-amber {
    background: rgba(245, 158, 11, 0.15);
    color: #fbbf24;
    border-color: rgba(245, 158, 11, 0.4);
  }

  /* Quick Ratio Benchmark Strip */
  .ratio-quick-strip {
    display: flex;
    align-items: center;
    gap: 4px;
  }
  .ratio-chip {
    background: #111827;
    color: #94a3b8;
    border: 1px solid #1f2937;
    padding: 3px 7px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    cursor: pointer;
  }
  .ratio-chip:hover, .ratio-chip.active {
    background: rgba(168, 85, 247, 0.2);
    color: #d8b4fe;
    border-color: #a855f7;
  }

  /* Main 3-Pane Workspace */
  .workspace {
    flex: 1;
    display: grid;
    grid-template-columns: 330px 1fr 390px;
    overflow: hidden;
    position: relative;
  }
  .workspace.info-closed {
    grid-template-columns: 330px 1fr 0px;
  }
  .workspace.fullscreen-chart {
    grid-template-columns: 1fr !important;
  }
  .workspace.fullscreen-chart .left-pane,
  .workspace.fullscreen-chart .right-pane {
    display: none !important;
  }

  /* Left Pane: Watchlist & Asset Explorer */
  .left-pane {
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  .left-mode-tabs {
    display: grid;
    grid-template-columns: 1fr 1fr 1fr;
    background: #090d14;
    border-bottom: 1px solid var(--border);
    padding: 4px;
    gap: 4px;
  }
  .mode-tab {
    padding: 6px 8px;
    text-align: center;
    font-weight: 700;
    font-size: 11px;
    border-radius: 4px;
    cursor: pointer;
    color: var(--muted);
    transition: all 0.15s;
  }
  .mode-tab.active {
    background: #162236;
    color: #38bdf8;
    border: 1px solid rgba(56, 189, 248, 0.35);
  }

  /* Watchlist Controls */
  .wl-header {
    padding: 8px 10px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 6px;
    background: #0b1019;
  }
  .wl-group-row {
    display: flex;
    gap: 5px;
    align-items: center;
  }
  .wl-select {
    flex: 1;
    background: #131c2c;
    color: #fff;
    border: 1px solid #293852;
    padding: 5px 8px;
    border-radius: 5px;
    font-weight: 700;
    font-size: 12px;
  }
  .icon-btn {
    background: #141d2d;
    color: #94a3b8;
    border: 1px solid #24324a;
    width: 26px;
    height: 26px;
    border-radius: 4px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    font-size: 12px;
  }
  .icon-btn:hover {
    color: #fff;
    border-color: var(--accent);
    background: #1c2940;
  }

  /* Asset Explorer Subtabs */
  .explorer-subtabs {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 3px;
    padding: 6px 8px;
    background: #0b1019;
    border-bottom: 1px solid var(--border);
  }
  .sub-tab {
    padding: 4px;
    text-align: center;
    font-size: 10px;
    font-weight: 700;
    border-radius: 4px;
    cursor: pointer;
    color: #94a3b8;
    background: #111826;
    border: 1px solid transparent;
  }
  .sub-tab.active {
    color: #fff;
    background: #1d2b44;
    border-color: #38bdf8;
  }

  .search-box {
    padding: 6px 8px;
    border-bottom: 1px solid var(--border);
    background: #0b1019;
  }
  .search-input {
    width: 100%;
    background: #131b2b;
    border: 1px solid #26354d;
    color: #fff;
    padding: 6px 9px;
    border-radius: 5px;
    font-size: 11px;
  }
  .search-input:focus {
    outline: none;
    border-color: var(--accent);
  }

  .perf-filter-btn {
    background: #111827;
    border: 1px solid #1f293d;
    color: #94a3b8;
    padding: 3px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s;
  }
  .perf-filter-btn:hover {
    color: #fff;
    border-color: #38bdf8;
  }
  .perf-filter-btn.active {
    background: #1e293b;
    border-color: #38bdf8;
    color: #38bdf8;
  }
  .sort-chip {
    background: #0f172a;
    border: 1px solid #1e293b;
    color: #64748b;
    padding: 2px 5px;
    border-radius: 3px;
    font-size: 9.5px;
    font-weight: 700;
    cursor: pointer;
    transition: all 0.15s;
  }
  .sort-chip:hover {
    color: #cbd5e1;
    border-color: #334155;
  }
  .sort-chip.active {
    background: #1e293b;
    border-color: #f59e0b;
    color: #fbbf24;
  }

  /* Watchlist & Explorer Item List */
  .item-list {
    flex: 1;
    overflow-y: auto;
    divide-y: 1px solid #141c2b;
  }
  .wl-item {
    padding: 7px 10px;
    border-bottom: 1px solid #141c2b;
    display: flex;
    align-items: center;
    justify-content: space-between;
    cursor: pointer;
    transition: background 0.12s;
    gap: 6px;
  }
  .wl-item:hover {
    background: #141e30;
  }
  .wl-item.active {
    background: rgba(56, 189, 248, 0.13);
    border-left: 3px solid var(--accent);
  }
  .flag-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
    border: 1px solid rgba(255,255,255,0.2);
  }
  .flag-none { background: transparent; border-color: #334155; }
  .flag-green { background: #10b981; }
  .flag-amber { background: #f59e0b; }
  .flag-red { background: #ef4444; }
  .flag-blue { background: #38bdf8; }
  .flag-purple { background: #a855f7; }

  .type-tag {
    font-size: 9px;
    font-weight: 800;
    padding: 1px 4px;
    border-radius: 3px;
    text-transform: uppercase;
  }
  .type-stock { background: rgba(56, 189, 248, 0.15); color: #38bdf8; }
  .type-etf { background: rgba(245, 158, 11, 0.15); color: #fbbf24; }
  .type-sector { background: rgba(16, 185, 129, 0.15); color: #34d399; }
  .type-theme { background: rgba(168, 85, 247, 0.15); color: #c084fc; }
  .type-ratio { background: rgba(236, 72, 153, 0.15); color: #f472b6; }

  .rs-badge {
    font-size: 10px;
    font-weight: 800;
    padding: 1px 5px;
    border-radius: 4px;
    background: #1e293b;
    color: #e2e8f0;
  }
  .rs-badge.elite { background: rgba(16, 185, 129, 0.2); color: #34d399; border: 1px solid rgba(16,185,129,0.4); }
  .rs-badge.strong { background: rgba(56, 189, 248, 0.2); color: #38bdf8; }

  /* Center Pane: Interactive Chart */
  .center-pane {
    display: flex;
    flex-direction: column;
    background: var(--bg);
    overflow: hidden;
    position: relative;
    min-height: 0;
    height: 100%;
  }
  .chart-toolbar {
    padding: 6px 12px;
    background: #0c111b;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: nowrap;
    flex-shrink: 0;
    overflow: hidden;
  }
  .chart-title-group {
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: nowrap;
    min-width: 0;
    overflow: hidden;
    white-space: nowrap;
    flex-shrink: 1;
  }
  .chart-main-sym {
    font-size: 15px;
    font-weight: 800;
    color: #fff;
    flex-shrink: 0;
  }
  .chart-main-name {
    font-size: 11px;
    color: #94a3b8;
    font-weight: 500;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 130px;
    flex-shrink: 1;
  }
  #hdr_climax_badge {
    flex-shrink: 0;
    white-space: nowrap;
    font-size: 10px;
    font-weight: 800;
    padding: 2px 7px;
    border-radius: 4px;
    box-sizing: border-box;
  }
  .ohlc-legend {
    display: none !important;
  }

  .chart-controls-right {
    display: flex;
    align-items: center;
    gap: 3px;
    flex-wrap: nowrap;
    flex-shrink: 0;
  }

  @media (max-width: 1450px) {
    .chart-main-name { max-width: 100px; }
  }
  @media (max-width: 1300px) {
    .chart-main-name { max-width: 60px; }
  }
  @media (max-width: 1150px) {
    .chart-main-name { display: none !important; }
    .chart-controls-right { gap: 2px; }
    .tf-btn { padding: 2px 4px !important; font-size: 9.5px !important; }
    .btn { padding: 3px 6px !important; font-size: 11px !important; }
  }
  .tf-btn {
    background: #121a29;
    color: #94a3b8;
    border: 1px solid #1f2d44;
    padding: 3px 6px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    cursor: pointer;
    white-space: nowrap;
  }
  .tf-btn.active, .tf-btn:hover {
    background: #1e2f4d;
    color: #fff;
    border-color: var(--accent);
  }

  /* Settings & Drawing Popovers */
  .floating-bar {
    background: rgba(14, 19, 29, 0.96);
    border-bottom: 1px solid var(--border);
    padding: 6px 12px;
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    z-index: 30;
    flex-shrink: 0;
  }
  .cfg-label {
    display: inline-flex;
    align-items: center;
    gap: 4px;
    font-size: 11px;
    color: #cbd5e1;
    cursor: pointer;
    user-select: none;
  }
  .swatch {
    width: 9px;
    height: 9px;
    border-radius: 2px;
    display: inline-block;
  }

  .chart-stage {
    flex: 1 1 0;
    min-height: 0;
    position: relative;
    width: 100%;
    overflow: hidden;
  }
  #chart_tv {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
  }
  #larsson_ribbon_svg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 3;
  }
  #draw_canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 10;
  }

  /* Right Pane: Toggleable Info & Performance Panel */
  .right-pane {
    background: var(--panel);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    padding: 10px;
    gap: 10px;
  }
  .workspace.info-closed .right-pane {
    display: none;
  }

  .info-card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 10px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .card-title {
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #94a3b8;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #1e293b;
    padding-bottom: 5px;
  }

  .perf-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 5px;
  }
  .perf-cell {
    background: #0b1019;
    border: 1px solid #1a2436;
    border-radius: 5px;
    padding: 5px 6px;
    text-align: center;
  }
  .perf-cell .k {
    font-size: 9px;
    color: var(--muted);
    font-weight: 700;
  }
  .perf-cell .v {
    font-size: 12px;
    font-weight: 800;
    margin-top: 2px;
  }
  .pos { color: #34d399; }
  .neg { color: #f87171; }
  .neu { color: #cbd5e1; }

  .kv-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 11px;
    padding: 2px 0;
  }
  .kv-row .k { color: #94a3b8; }
  .kv-row .v { font-weight: 700; color: #f1f5f9; }

  .ep-item {
    background: #0b1019;
    border: 1px solid #1e293b;
    border-left: 3px solid #10b981;
    border-radius: 5px;
    padding: 6px 8px;
    cursor: pointer;
    transition: background 0.12s;
  }
  .ep-item:hover {
    background: #141f33;
  }
  .ep-item.tier1 {
    border-left-color: #f59e0b;
    background: rgba(245, 158, 11, 0.06);
  }

  /* Universal Asset Chooser Modal */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    background: rgba(5, 8, 14, 0.82);
    backdrop-filter: blur(3px);
    display: none;
    align-items: center;
    justify-content: center;
    z-index: 1000;
  }
  .modal-box {
    background: #0e1420;
    border: 1px solid #293852;
    border-radius: 10px;
    width: 680px;
    max-width: 94vw;
    max-height: 82vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    box-shadow: 0 20px 50px rgba(0,0,0,0.65);
  }
  .modal-top {
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
  }
  .modal-tabs {
    display: flex;
    gap: 6px;
    padding: 8px 14px;
    background: #090d15;
    border-bottom: 1px solid var(--border);
  }
  .modal-list {
    flex: 1;
    overflow-y: auto;
    padding: 8px 14px;
    display: flex;
    flex-direction: column;
    gap: 4px;
  }
  .picker-row {
    padding: 7px 10px;
    border-radius: 6px;
    background: #131c2c;
    border: 1px solid #1e2b42;
    display: flex;
    align-items: center;
    justify-content: space-between;
    cursor: pointer;
  }
  .picker-row:hover {
    border-color: var(--accent);
    background: #18253b;
  }
  .ma-span-input {
    width: 38px;
    background: #131b2b;
    color: #fff;
    border: 1px solid #293852;
    border-radius: 4px;
    padding: 1px 3px;
    font-size: 11px;
    font-weight: 700;
    text-align: center;
  }
  .ma-span-input:focus {
    outline: none;
    border-color: var(--accent);
  }
  .wickless-toast {
    animation: slideInWickless 0.25s ease-out;
  }
  .wickless-toast:hover {
    filter: brightness(1.15);
  }
  @keyframes slideInWickless {
    from { opacity: 0; transform: translateY(16px); }
    to { opacity: 1; transform: translateY(0); }
  }
</style>
</head>
<body>

<!-- TOP HEADER: BRAND + UNIVERSAL ASSET / RATIO BAR + PANEL TOGGLES -->
<header class="top-header">
  <div class="brand-block">
    <div class="brand-title">
      <span>📈 EP Chart & Watchlist Studio</span>
      <span class="brand-badge">PORT 8789</span>
    </div>
  </div>

  <!-- Universal Asset & Ratio Bar -->
  <div class="asset-bar">
    <div class="part-pill" onclick="openAssetModal('a')" title="Click to choose Stock, SPDR ETF, Sector, or Theme">
      <span class="lbl" id="pill_a_type">STOCK</span>
      <span class="sym" id="pill_a_sym">SPY</span>
      <span class="nm" id="pill_a_name">SPDR S&P 500</span>
    </div>

    <button class="btn" id="btn_toggle_ratio" onclick="toggleRatioMode()" title="Enable or disable Ratio Chart (Part A ÷ Part B)">
      ⚖️ Ratio (A ÷ B)
    </button>

    <div id="ratio_controls_wrap" style="display:none; align-items:center; gap:6px;">
      <span style="font-weight:800; color:#a855f7; font-size:14px;">÷</span>
      <div class="part-pill" onclick="openAssetModal('b')" title="Click to choose Denominator (Stock, SPDR ETF, Sector, or Theme)">
        <span class="lbl" id="pill_b_type">ETF</span>
        <span class="sym" id="pill_b_sym">SPY</span>
        <span class="nm" id="pill_b_name">SPDR S&P 500</span>
      </div>
      <button class="btn" onclick="swapRatioParts()" title="Swap Numerator (A) and Denominator (B)">⇄ Swap</button>
      <button class="btn btn-emerald" onclick="addCurrentChartToWatchlist()" title="Save this Ratio Pair to Active Watchlist">+ Save Ratio</button>
    </div>

    <!-- Quick Benchmark Ratio Chips -->
    <div class="ratio-quick-strip">
      <span style="color:var(--muted); font-size:10px; margin-right:2px;">vs:</span>
      <span class="ratio-chip" id="qchip_off" onclick="setQuickRatio('')">Price</span>
      <span class="ratio-chip" id="qchip_SPY" onclick="setQuickRatio('SPY')">÷SPY</span>
      <span class="ratio-chip" id="qchip_QQQ" onclick="setQuickRatio('QQQ')">÷QQQ</span>
      <span class="ratio-chip" id="qchip_IWM" onclick="setQuickRatio('IWM')">÷IWM</span>
      <span class="ratio-chip" id="qchip_XBI" onclick="setQuickRatio('XBI')">÷XBI</span>
      <span class="ratio-chip" id="qchip_SMH" onclick="setQuickRatio('SMH')">÷SMH</span>
      <span class="ratio-chip" id="qchip_SECTOR" onclick="setQuickRatioSector()" title="Divide by this asset's own Sector Index">÷Sector</span>
      <span class="ratio-chip" id="qchip_THEME" onclick="setQuickRatioTheme()" title="Divide by this asset's Primary Theme Index">÷Theme</span>
    </div>
  </div>

  <!-- Right Header Controls -->
  <div style="display:flex; align-items:center; gap:6px;">
    <button class="btn btn-emerald" onclick="addCurrentChartToWatchlist()" title="Add current symbol or ratio to active watchlist">
      ⭐ + Watchlist
    </button>
    <button class="btn" id="btn_top_fullscreen" onclick="toggleFullscreenChart()" title="Enlarge chart to full width (or press Esc to restore)" style="border-color:rgba(56,189,248,0.45); color:#38bdf8; font-weight:700;">
      ⛶ Enlarge Chart
    </button>
    <button class="btn active" id="btn_toggle_info" onclick="toggleInfoPanel()" title="Open or collapse the right-hand Performance & Info Panel">
      📊 Info Panel
    </button>
  </div>
</header>

<!-- MAIN 3-PANE WORKSPACE -->
<div class="workspace" id="main_workspace">

  <!-- LEFT PANE: ORGANIZED WATCHLISTS & UNIVERSAL EXPLORER -->
  <aside class="left-pane">
    <div class="left-mode-tabs">
      <div class="mode-tab active" id="ltab_watchlists" onclick="switchLeftTab('watchlists')">⭐ Watchlists</div>
      <div class="mode-tab" id="ltab_explorer" onclick="switchLeftTab('explorer')">🧭 Explorer</div>
      <div class="mode-tab" id="ltab_alerts" onclick="switchLeftTab('alerts')">🚨 Alerts <span id="ltab_alerts_badge" style="display:none; background:#f43f5e; color:#fff; border-radius:10px; padding:1px 5px; font-size:9px; font-weight:800; margin-left:2px;">0</span></div>
    </div>

    <!-- WATCHLISTS VIEW -->
    <div id="view_watchlists" style="display:flex; flex-direction:column; flex:1; overflow:hidden;">
      <div class="wl-header">
        <div class="wl-group-row">
          <select id="wl_group_select" class="wl-select" onchange="onWatchlistGroupChange()"></select>
          <button class="icon-btn" onclick="createNewWatchlistGroup()" title="Create New Watchlist Folder">➕</button>
          <button class="icon-btn" onclick="renameCurrentWatchlistGroup()" title="Rename Watchlist Folder">✏️</button>
          <button class="icon-btn" onclick="deleteCurrentWatchlistGroup()" title="Delete Watchlist Folder">🗑️</button>
          <button class="icon-btn" onclick="exportWatchlistTradingView()" title="Export Watchlist to TradingView">📤</button>
        </div>

        <!-- TWS Live Developing Daily Bar Polling Control Bar -->
        <div id="tws_poll_control_bar" style="display:flex; align-items:center; justify-content:space-between; gap:6px; padding:5px 7px; border-radius:6px; background:#0b111e; border:1px solid #1e2d45;">
          <label class="cfg-label" style="font-size:11px; font-weight:700; color:#e2e8f0; gap:5px;" title="Poll Interactive Brokers TWS API (with automatic yfinance/datastore fallback & TWS pacing compliance) to build real-time developing daily bars for the Portfolio watchlist and alert on ML Pivot High/Low detections">
            <input type="checkbox" id="cfg_tws_live_poll" onchange="toggleTwsLivePolling(this.checked)">
            <span>📡 Poll TWS Developing Bar</span>
          </label>
          <div style="display:flex; align-items:center; gap:4px;">
            <span id="tws_poll_status_badge" style="font-size:9px; font-weight:800; padding:2px 5px; border-radius:4px; background:#162032; color:#94a3b8; border:1px solid #26354d; white-space:nowrap;">OFF</span>
            <button class="icon-btn" id="btn_toggle_tws_alerts" onclick="toggleHideTwsAlerts()" style="width:auto; min-width:22px; height:22px; padding:0 5px; font-size:10px; font-weight:800;" title="Show or hide the Real-Time ML Pivot Alert Banner">🔔</button>
            <button class="icon-btn" id="btn_tws_poll_now" onclick="triggerTwsPollNow()" style="width:22px; height:22px; font-size:11px;" title="Poll TWS Developing Daily Bars & Score 6 ML Pivot Models Now">🔄</button>
          </div>
        </div>

        <div style="display:flex; gap:5px; align-items:center;">
          <input type="text" id="wl_filter_input" class="search-input" placeholder="Filter watchlist items..." oninput="renderWatchlistItems()">
          <select id="wl_flag_filter" onchange="renderWatchlistItems()" style="background:#131b2b; color:#cbd5e1; border:1px solid #26354d; padding:5px; border-radius:5px; font-size:10px;">
            <option value="all">All Flags</option>
            <option value="green">🟢 Green</option>
            <option value="amber">🟡 Amber</option>
            <option value="red">🔴 Red</option>
            <option value="blue">🔵 Blue</option>
            <option value="purple">🟣 Purple</option>
          </select>
        </div>
      </div>
      <div class="item-list" id="wl_items_container"></div>
    </div>

    <!-- UNIVERSE EXPLORER VIEW (STOCKS / SPDR ETFs / SECTORS / THEMES) -->
    <div id="view_explorer" style="display:none; flex-direction:column; flex:1; overflow:hidden;">
      <div id="explorer_main_pane" style="display:flex; flex-direction:column; flex:1; overflow:hidden;">
        <div class="explorer-subtabs">
          <div class="sub-tab active" id="ex_tab_etf" onclick="switchExplorerCategory('etf')">SPDR / ETFs</div>
          <div class="sub-tab" id="ex_tab_sector" onclick="switchExplorerCategory('sector')">Sectors (154)</div>
          <div class="sub-tab" id="ex_tab_theme" onclick="switchExplorerCategory('theme')">Themes (187)</div>
          <div class="sub-tab" id="ex_tab_stock" onclick="switchExplorerCategory('stock')">Stocks (<span id="stock_tab_count">Active</span>)</div>
        </div>

        <!-- Performance / Leaderboard Controls (for Sectors & Themes) -->
        <div id="group_perf_controls" style="display:none; background:#090d16; border-bottom:1px solid var(--border); padding:6px 8px; flex-direction:column; gap:5px;">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:4px;">
            <div style="display:flex; gap:3px;">
              <button class="perf-filter-btn active" id="btn_grp_view_leaderboard" onclick="setGroupViewFilter('leaderboard')">🏆 Leaderboard</button>
              <button class="perf-filter-btn" id="btn_grp_view_emerging" onclick="setGroupViewFilter('emerging')" title="Top Emerging with score >= 65">🔥 Top Emerging</button>
              <button class="perf-filter-btn" id="btn_grp_view_headwind" onclick="setGroupViewFilter('headwind')" title="Severe Headwinds / Vetoes">🚫 Headwinds</button>
            </div>
            <div style="font-size:10px; color:#94a3b8; font-weight:700;" id="grp_filter_count_label">154 Sectors</div>
          </div>
          <div style="display:flex; align-items:center; justify-content:space-between; gap:4px;">
            <div style="display:flex; align-items:center; gap:2px; font-size:10px; color:#94a3b8; flex-wrap:wrap;">
              <span style="font-size:9.5px; font-weight:700; color:#64748b; margin-right:2px;">Sort:</span>
              <button class="sort-chip active" id="sort_grp_score" onclick="setGroupSortKey('score')">Score</button>
              <button class="sort-chip" id="sort_grp_ret_1d" onclick="setGroupSortKey('ret_1d')">1D %</button>
              <button class="sort-chip" id="sort_grp_ret_1w" onclick="setGroupSortKey('ret_1w')">1W %</button>
              <button class="sort-chip" id="sort_grp_ret_1m" onclick="setGroupSortKey('ret_1m')">1M %</button>
              <button class="sort-chip" id="sort_grp_ret_3m" onclick="setGroupSortKey('ret_3m')">3M %</button>
              <button class="sort-chip" id="sort_grp_ret_ytd" onclick="setGroupSortKey('ret_ytd')">YTD %</button>
            </div>
            <button class="icon-btn" id="btn_grp_sort_dir" onclick="toggleGroupSortDir()" style="width:20px; height:20px; font-size:10px; font-weight:800;" title="Toggle Ascending / Descending">▼</button>
          </div>
        </div>

        <!-- Performance / Contraction Controls (for Stocks) -->
        <div id="stock_perf_controls" style="display:none; background:#090d16; border-bottom:1px solid var(--border); padding:6px 8px; flex-direction:column; gap:5px;">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:4px; flex-wrap:wrap;">
            <div style="display:flex; align-items:center; gap:3px;">
              <button class="perf-filter-btn" id="btn_stock_contracting" onclick="toggleStockContractionFilter()" title="Filter to stocks currently coiling tightly within contraction range (unbroken VCP / Coils)">⚡ Coiling Now</button>
              <select id="sel_stock_contraction_type" onchange="onStockContractionTypeChange()" style="background:#131b2b; color:#cbd5e1; border:1px solid #26354d; padding:2px 5px; border-radius:4px; font-size:10px; display:none;">
                <option value="all">All Types</option>
                <option value="1">Type 1: Symmetrical VCP</option>
                <option value="2">Type 2: Alternate Funnel</option>
                <option value="3">Type 3: Ascending Coil</option>
                <option value="4">Type 4: Descending Coil</option>
                <option value="5">Type 5: Inside-Bar Coil</option>
              </select>
              <select id="sel_stock_contraction_ratio" onchange="onStockContractionRatioChange()" style="background:#131b2b; color:#cbd5e1; border:1px solid #26354d; padding:2px 5px; border-radius:4px; font-size:10px; display:none;">
                <option value="0.85">Ratio ≤ 0.85x</option>
                <option value="0.70">Ratio ≤ 0.70x</option>
                <option value="0.50">Ratio ≤ 0.50x (50% Cut)</option>
              </select>
            </div>
            <div style="font-size:10px; color:#94a3b8; font-weight:700;" id="stock_filter_count_label">1,802 Stocks</div>
          </div>
          <div style="display:flex; align-items:center; justify-content:space-between; gap:4px;">
            <div style="display:flex; align-items:center; gap:2px; font-size:10px; color:#94a3b8; flex-wrap:wrap;">
              <span style="font-size:9.5px; font-weight:700; color:#64748b; margin-right:2px;">Sort:</span>
              <button class="sort-chip active" id="sort_stk_rs_score" onclick="setStockSortKey('rs_score')">RS</button>
              <button class="sort-chip" id="sort_stk_ret_1d" onclick="setStockSortKey('ret_1d')" title="1-Day Return %">1D %</button>
              <button class="sort-chip" id="sort_stk_ret_3w" onclick="setStockSortKey('ret_3w')" title="3-Week (15 Sessions) Return %">3W %</button>
              <button class="sort-chip" id="sort_stk_ret_3m" onclick="setStockSortKey('ret_3m')" title="3-Month Return %">3M %</button>
              <div style="display:inline-flex; align-items:center; gap:2px;">
                <button class="sort-chip" id="sort_stk_since_date" onclick="setStockSortKey('since_date')" title="Return Since Selected Date">Since</button>
                <input type="date" id="input_stk_since_date" onchange="onSinceDateChanged(this.value)" style="display:none; background:#131b2b; color:#38bdf8; border:1px solid #26354d; padding:1px 3px; border-radius:3px; font-size:9px; height:18px; outline:none; cursor:pointer;" title="Choose baseline date">
              </div>
              <button class="sort-chip" id="sort_stk_max_ratio" onclick="setStockSortKey('max_ratio')" title="Contraction Ratio (Tightest First)">Ratio</button>
              <button class="sort-chip" id="sort_stk_age_bars" onclick="setStockSortKey('age_bars')" title="Age (Freshest First)">Age</button>
              <button class="sort-chip" id="sort_stk_adr_pct" onclick="setStockSortKey('adr_pct')">ATR %</button>
            </div>
            <button class="icon-btn" id="btn_stk_sort_dir" onclick="toggleStockSortDir()" style="width:20px; height:20px; font-size:10px; font-weight:800;" title="Toggle Ascending / Descending">▼</button>
          </div>
        </div>

        <div class="search-box">
          <input type="text" id="explorer_search" class="search-input" placeholder="Search ticker, SPDR (XBI), sector, or theme..." oninput="onExplorerSearch()">
        </div>
        <div class="item-list" id="explorer_items_container"></div>
      </div>

      <!-- Constituent Stocks Drill-Down View -->
      <div id="explorer_drilldown_pane" style="display:none; flex-direction:column; flex:1; overflow:hidden; background:#070b12;">
        <div style="padding:8px 10px; background:#0c121e; border-bottom:1px solid var(--border); display:flex; flex-direction:column; gap:6px;">
          <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
            <button class="btn" onclick="closeExplorerDrilldown()" style="padding:3px 8px; font-size:11px; font-weight:700; color:#38bdf8; background:#162236; border:1px solid rgba(56,189,248,0.4);">← Back</button>
            <div style="flex:1; min-width:0; text-align:center;">
              <div id="dd_title" style="font-size:13px; font-weight:800; color:#fff; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">Theme Name</div>
              <div id="dd_subtitle" style="font-size:10px; color:#94a3b8; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;">Loading...</div>
            </div>
            <button class="btn" id="btn_dd_chart" style="padding:3px 8px; font-size:11px; font-weight:700; color:#34d399; background:#064e3b; border:1px solid rgba(52,211,153,0.4);" title="View Synthetic Candlestick Index Chart for this Group">📊 Chart</button>
          </div>
          <!-- Constituent stock sort bar -->
          <div style="display:flex; align-items:center; justify-content:space-between; gap:4px; font-size:10px;">
            <div style="display:flex; align-items:center; gap:2px; flex-wrap:wrap;">
              <span style="color:#64748b; font-weight:700; margin-right:2px;">Sort:</span>
              <button class="sort-chip active" id="dd_sort_w1" onclick="setDdSortKey('w1')">1W %</button>
              <button class="sort-chip" id="dd_sort_d1" onclick="setDdSortKey('d1')">1D %</button>
              <button class="sort-chip" id="dd_sort_m1" onclick="setDdSortKey('m1')">1M %</button>
              <button class="sort-chip" id="dd_sort_m3" onclick="setDdSortKey('m3')">3M %</button>
              <button class="sort-chip" id="dd_sort_ytd" onclick="setDdSortKey('ytd')">YTD %</button>
              <button class="sort-chip" id="dd_sort_price" onclick="setDdSortKey('price')">Price</button>
              <button class="sort-chip" id="dd_sort_dvol_m" onclick="setDdSortKey('dvol_m')">$Vol</button>
              <button class="sort-chip" id="dd_sort_adr_pct" onclick="setDdSortKey('adr_pct')" title="Daily 20-Day ATR %">ATR%</button>
              <button class="sort-chip" id="dd_sort_ext_sma50_adr" onclick="setDdSortKey('ext_sma50_adr')" title="50MA ATR Multiple">50MA Ext</button>
            </div>
            <button class="icon-btn" id="btn_dd_sort_dir" onclick="toggleDdSortDir()" style="width:20px; height:20px; font-size:10px; font-weight:800;">▼</button>
          </div>
          <input type="text" id="dd_search_input" class="search-input" placeholder="Filter constituent stocks by symbol..." oninput="renderDrilldownStocks()">
        </div>
        <div class="item-list" id="dd_stocks_container" style="flex:1; overflow-y:auto;"></div>
      </div>
    </div>

    <!-- REAL-TIME ML PIVOT ALERTS VIEW -->
    <div id="view_alerts" style="display:none; flex-direction:column; flex:1; overflow:hidden;">
      <div class="wl-header" style="gap:6px; padding:8px 10px;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
          <div style="display:flex; align-items:center; gap:6px;">
            <span style="font-size:12px; font-weight:900; color:#fbbf24;">🚨 ML PIVOT ALERTS</span>
            <span id="alerts_header_count" style="font-size:10px; font-weight:800; padding:1px 6px; border-radius:10px; background:rgba(245,158,11,0.2); color:#fbbf24; border:1px solid rgba(245,158,11,0.4);">0</span>
          </div>
          <div style="display:flex; align-items:center; gap:4px;">
            <button class="btn" id="btn_alerts_tab_audio" onclick="toggleTwsAlertAudio()" style="padding:2px 7px; font-size:10px;" title="Toggle Audio Chime">🔊 Audio ON</button>
            <button class="btn" onclick="testSpecialWicklessSound()" style="padding:2px 7px; font-size:10px; color:#fbbf24; border:1px solid rgba(245,158,11,0.4);" title="Test Real-Time Wickless Pivot Audio Chime">🎵 Test WL Sound</button>
            <button class="btn" onclick="openWicklessLogModal()" style="padding:2px 7px; font-size:10px; color:#38bdf8; border:1px solid rgba(56,189,248,0.4);" title="View Documented Detections Log (CSV)">📁 WL Log</button>
            <button class="btn" onclick="clearTwsPivotAlerts()" style="padding:2px 7px; font-size:10px; color:#fca5a5;" title="Clear all alerts">✕ Clear</button>
          </div>
        </div>
        <div style="display:flex; gap:5px; align-items:center; margin-top:2px;">
          <input type="text" id="alerts_search_input" class="search-input" placeholder="Filter alerts (symbol, type)..." oninput="renderTwsAlertTab()">
          <select id="alerts_filter_select" onchange="renderTwsAlertTab()" style="background:#131b2b; color:#cbd5e1; border:1px solid #26354d; padding:4px 6px; border-radius:5px; font-size:10px;">
            <option value="all">All Alerts</option>
            <option value="futures">Futures (NQ/GC/CL/BTC)</option>
            <option value="stocks">Equities</option>
            <option value="high">Pivot Highs</option>
            <option value="low">Pivot Lows</option>
          </select>
        </div>
      </div>
      <div class="item-list" id="alerts_items_container" style="flex:1; overflow-y:auto; padding:6px; display:flex; flex-direction:column; gap:6px;"></div>
    </div>
  </aside>

  <!-- CENTER PANE: CHART ENGINE, SETTINGS, LARSSON LINE, EP MARKERS & DRAWINGS -->
  <main class="center-pane">
    <div class="chart-toolbar">
      <div class="chart-title-group">
        <div class="center-view-tabs" style="display:flex; align-items:center; gap:3px; margin-right:8px;">
          <button class="btn active" id="cview_btn_chart" onclick="switchCenterView('chart')" style="padding:2px 8px; font-size:11px; font-weight:800;" title="Interactive Candlestick Chart View">📈 Chart</button>
          <button class="btn" id="cview_btn_alerts" onclick="switchCenterView('alerts')" style="padding:2px 8px; font-size:11px; font-weight:800; border-color:rgba(245,158,11,0.45); color:#fbbf24;" title="Dedicated Real-Time ML Pivot Alerts Window">🚨 Alerts Window <span id="cview_alerts_badge" style="display:none; background:#f43f5e; color:#fff; border-radius:8px; padding:0 5px; font-size:9px; font-weight:800; margin-left:3px;">0</span></button>
        </div>
        <span class="type-tag type-stock" id="hdr_asset_type">ETF</span>
        <span class="chart-main-sym" id="hdr_asset_sym">SPY</span>
        <span class="chart-main-name" id="hdr_asset_name">SPDR S&P 500 ETF Trust</span>
        <span id="hdr_ep_count_badge" style="display:none; background:rgba(16,185,129,0.18); color:#34d399; border:1px solid rgba(16,185,129,0.4); padding:2px 6px; border-radius:4px; font-size:10px; font-weight:700;"></span>
        <span id="hdr_climax_badge" style="display:none; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:800;"></span>
        <span id="hdr_contraction_badge" style="display:none; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:800; cursor:help;"></span>
        <span id="hdr_dev_bar_badge" style="display:none; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:800; background:rgba(56,189,248,0.16); color:#38bdf8; border:1px solid rgba(56,189,248,0.4);"></span>
        <span id="hdr_ticker_atr_badge" style="display:none; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:800; background:rgba(56,189,248,0.15); color:#38bdf8; border:1px solid rgba(56,189,248,0.4);" title="Daily ATR% and 50MA Extension"></span>
        <div class="ohlc-legend" id="ohlc_legend"></div>
      </div>

      <div class="chart-controls-right">
        <!-- NQ/Futures Intraday Interval Switcher (1D / 4H / 1H / 15M / 5M) -->
        <div id="nq_interval_group" style="display:flex; align-items:center; gap:2px; background:#0b111e; border:1px solid rgba(56,189,248,0.45); border-radius:6px; padding:2px;" title="Bar Interval (5m, 15m, 1h, and 4h Intraday Pivot & Excursion Models active on Futures)">
          <button class="tf-btn active" id="iv_1d" onclick="setChartInterval('1d')" style="padding:2px 6px; font-size:10px;">1D</button>
          <button class="tf-btn" id="iv_4h" onclick="setChartInterval('4h')" style="padding:2px 6px; font-size:10px;" title="4-Hour Intraday Pivot & Excursion Model">4H</button>
          <button class="tf-btn" id="iv_1h" onclick="setChartInterval('1h')" style="padding:2px 6px; font-size:10px;" title="1-Hour Intraday Pivot & Excursion Model">1H</button>
          <button class="tf-btn" id="iv_15m" onclick="setChartInterval('15m')" style="padding:2px 6px; font-size:10px;" title="15-Minute Intraday Pivot & Excursion Model">15M</button>
          <button class="tf-btn" id="iv_5m" onclick="setChartInterval('5m')" style="padding:2px 6px; font-size:10px;" title="5-Minute Intraday Pivot & Excursion Model">5M</button>
        </div>

        <!-- Futures Model Mode Toggle: Current (With Wick) vs ⚡ Wickless (Intrabar Touch) -->
        <div id="futures_model_mode_group" style="display:none; align-items:center; gap:2px; background:#0b111e; border:1px solid rgba(245,158,11,0.45); border-radius:6px; padding:2px; margin-right:4px;" title="Futures Pivot Model Mode: Current (Rejection Wick at Close) vs ⚡ Wickless (Intrabar Extreme Touch)">
          <button class="tf-btn active" id="btn_mode_current" onclick="setFuturesModelMode('current')" style="padding:2px 6px; font-size:10px; font-weight:700;" title="Current Model: Uses wicks and bar close rejection">Current (Wick)</button>
          <button class="tf-btn" id="btn_mode_wickless" onclick="setFuturesModelMode('wickless')" style="padding:2px 6px; font-size:10px; font-weight:700; color:#fbbf24;" title="⚡ Wickless Model: Pure intrabar touch at extreme edge of wick with 0 lag">⚡ Wickless</button>
        </div>

        <!-- Timeframe History Buttons -->
        <button class="tf-btn" id="tf_3m" onclick="setHistoryWindow('3m')" title="3 Months">3M</button>
        <button class="tf-btn" id="tf_6m" onclick="setHistoryWindow('6m')" title="6 Months">6M</button>
        <button class="tf-btn" id="tf_1y" onclick="setHistoryWindow('1y')" title="1 Year">1Y</button>
        <button class="tf-btn active" id="tf_2y" onclick="setHistoryWindow('2y')" title="2 Years">2Y</button>
        <button class="tf-btn" id="tf_5y" onclick="setHistoryWindow('5y')" title="5 Years">5Y</button>
        <button class="tf-btn" id="tf_10y" onclick="setHistoryWindow('10y')" title="10 Years">10Y</button>
        <button class="tf-btn" id="tf_full" onclick="setHistoryWindow('full')" title="Full Available History (All Bars)">MAX</button>

        <button class="btn" onclick="resetChartZoom()" title="Fit chart to window">🎯 Fit</button>
        <button class="btn active" id="btn_settings_bar" onclick="toggleSettingsBar()" title="Toggle Indicators & Larsson Line settings">⚙️ Indicators</button>
        <button class="btn" id="btn_draw_bar" onclick="toggleDrawBar()">✏️ Draw</button>
        <button class="btn" id="btn_fullscreen" onclick="toggleFullscreenChart()" title="Enlarge chart to full width (or press Esc to restore)" style="border-color:rgba(56,189,248,0.45); color:#38bdf8; font-weight:700;">⛶ Enlarge</button>
      </div>
    </div>

    <!-- Chart View Container (Settings Bar, Draw Bar & Candlestick Canvas) -->
    <div id="chart_view_container" style="display:flex; flex-direction:column; flex:1; min-height:0; position:relative;">
      <!-- Hidden compatibility hook for test suite (alerts are displayed in dedicated window tabs) -->
      <div id="tws_pivot_alert_bar" style="display:none !important;">
        <span id="tws_alert_banner_title"></span>
        <div id="tws_alert_chips_wrap"></div>
        <button id="btn_tws_alert_audio" onclick="toggleTwsAlertAudio()"></button>
      </div>

    <!-- Customizable Indicator, EMA/SMA Periods, Larsson Line & EP/Climax Marker Settings Bar -->
    <div class="floating-bar" id="settings_bar">
      <span class="cfg-label" title="Toggle & customize EMA 1 period (e.g. 8 or 12)">
        <input type="checkbox" id="cfg_ema8" onchange="updateIndicatorVisibility()">
        <span class="swatch" style="background:#a855f7;"></span>
        <input type="number" id="cfg_ema_span_0" value="8" min="2" max="500" class="ma-span-input" onchange="onMaSpanChange()"> EMA
      </span>
      <span class="cfg-label" title="Toggle & customize EMA 2 period">
        <input type="checkbox" id="cfg_ema10" checked onchange="updateIndicatorVisibility()">
        <span class="swatch" style="background:#38bdf8;"></span>
        <input type="number" id="cfg_ema_span_1" value="10" min="2" max="500" class="ma-span-input" onchange="onMaSpanChange()"> EMA
      </span>
      <span class="cfg-label" title="Toggle & customize EMA 3 period">
        <input type="checkbox" id="cfg_ema20" checked onchange="updateIndicatorVisibility()">
        <span class="swatch" style="background:#f59e0b;"></span>
        <input type="number" id="cfg_ema_span_2" value="20" min="2" max="500" class="ma-span-input" onchange="onMaSpanChange()"> EMA
      </span>
      <span class="cfg-label" title="Toggle & customize EMA 4 period">
        <input type="checkbox" id="cfg_ema21" onchange="updateIndicatorVisibility()">
        <span class="swatch" style="background:#22d3ee;"></span>
        <input type="number" id="cfg_ema_span_3" value="21" min="2" max="500" class="ma-span-input" onchange="onMaSpanChange()"> EMA
      </span>
      <span class="cfg-label" title="Toggle & customize SMA 1 period">
        <input type="checkbox" id="cfg_sma50" checked onchange="updateIndicatorVisibility()">
        <span class="swatch" style="background:#10b981;"></span>
        <input type="number" id="cfg_sma_span_0" value="50" min="2" max="500" class="ma-span-input" onchange="onMaSpanChange()"> SMA
      </span>
      <span class="cfg-label" title="Toggle & customize SMA 2 period">
        <input type="checkbox" id="cfg_sma200" checked onchange="updateIndicatorVisibility()">
        <span class="swatch" style="background:#ef4444;"></span>
        <input type="number" id="cfg_sma_span_1" value="200" min="2" max="500" class="ma-span-input" onchange="onMaSpanChange()"> SMA
      </span>

      <label class="cfg-label"><input type="checkbox" id="cfg_volume" onchange="updateIndicatorVisibility()">📊 Volume + 20MA</label>
      <label class="cfg-label"><input type="checkbox" id="cfg_rs_line" checked onchange="updateIndicatorVisibility()"><span class="swatch" style="background:#ec4899;"></span>RS Line vs SPY</label>
      <label class="cfg-label"><input type="checkbox" id="cfg_ep_markers" checked onchange="renderEPMarkers()">⚡ Strong EP Markers</label>
      <span class="cfg-label" title="Toggle Uptrend & Downtrend Pivot-High markers (🔥 UT High / 🔻 DT High) above the probability threshold">
        <input type="checkbox" id="cfg_climax_markers" checked onchange="renderEPMarkers()">🔥 Pivot Highs
      </span>
      <span class="cfg-label" title="Toggle Uptrend & Downtrend Pivot-Low markers (💎 UT Low / 🟢 DT Low) above the probability threshold">
        <input type="checkbox" id="cfg_pivot_low_markers" checked onchange="renderEPMarkers()">💎 Pivot Lows
      </span>
      <span class="cfg-label" title="Toggle Major Trend Reversal markers (👑 Major Top: Uptrend -> Downtrend Breakdown / 🚀 Major Bottom: Downtrend -> Uptrend Turnaround)">
        <input type="checkbox" id="cfg_major_rev_markers" checked onchange="renderEPMarkers()">👑 Major Reversals
      </span>
      <span class="cfg-label" title="Toggle Bullish Higher-Low Floor markers (🛡️ HL Floor: candle makes higher low holding dynamic support)">
        <input type="checkbox" id="cfg_hl_floor_markers" checked onchange="renderEPMarkers()">🛡️ HL Floors
      </span>
      <span class="cfg-label" title="Toggle Bearish Lower-Low Ceiling markers (🧱 LL Ceiling: candle bounce ceiling before rollover into lower low)">
        <input type="checkbox" id="cfg_ll_ceiling_markers" checked onchange="renderEPMarkers()">🧱 LL Ceilings
      </span>
      <label class="cfg-label" style="background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.35); padding:2px 6px; border-radius:4px; color:#38bdf8; font-weight:700;" title="Volatility-Adaptive Auto Threshold: Automatically sets each ML model's threshold based on ticker ADR% & ATR(14)/ATR(50) expansion (scales Tops UP 48–65% in high vol, Pullback Lows DOWN 42–50%, and Washout Lows to 58% during vol spikes)">
        <input type="checkbox" id="cfg_auto_vol_thresh" onchange="onAutoVolThreshChange()">⚡ Auto Threshold <span id="lbl_auto_vol_regime" style="font-size:9px; color:#fbbf24; font-weight:800;"></span>
      </label>
      <div id="per_model_thresh_group" style="display:flex; align-items:center; gap:5px; background:#0d1524; border:1px solid #1e293b; border-radius:5px; padding:2px 6px;" title="Separate ML Probability Thresholds (%) for each of the 8 Pivot Models">
        <span class="cfg-label" style="font-size:10px; color:#94a3b8;" title="Quick-set all 8 model thresholds at once">All:<input type="number" id="cfg_climax_thresh" value="50" min="20" max="90" step="5" class="ma-span-input" style="width:36px;" onchange="onMasterClimaxThreshChange()" oninput="onMasterClimaxThreshChange()">%</span>
        <span class="cfg-label" style="font-size:10px; color:#fb923c;" title="Model 1: Uptrend Pivot High (🔥 UT High) threshold % (Empirical Default: 55%)">🔥UT-H<input type="number" id="cfg_thr_ut_high" value="55" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('ut_high')" oninput="onModelThreshInput('ut_high')"></span>
        <span class="cfg-label" style="font-size:10px; color:#38bdf8;" title="Model 2: Uptrend Pivot Low (💎 UT Low) threshold % (Empirical Default: 45%)">💎UT-L<input type="number" id="cfg_thr_ut_low" value="45" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('ut_low')" oninput="onModelThreshInput('ut_low')"></span>
        <span class="cfg-label" style="font-size:10px; color:#c084fc;" title="Model 3: Downtrend Pivot High (🔻 DT High) threshold % (Empirical Default: 55%)">🔻DT-H<input type="number" id="cfg_thr_dt_high" value="55" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('dt_high')" oninput="onModelThreshInput('dt_high')"></span>
        <span class="cfg-label" style="font-size:10px; color:#4ade80;" title="Model 4: Downtrend Pivot Low (🟢 DT Low) threshold % (Empirical Default: 50%)">🟢DT-L<input type="number" id="cfg_thr_dt_low" value="50" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('dt_low')" oninput="onModelThreshInput('dt_low')"></span>
        <span class="cfg-label" style="font-size:10px; color:#fbbf24;" title="Model 5: Major Uptrend Reversal Top (👑 Major Top) threshold % (Empirical Default: 50%)">👑Maj-T<input type="number" id="cfg_thr_maj_ut_top" value="50" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('maj_ut_top')" oninput="onModelThreshInput('maj_ut_top')"></span>
        <span class="cfg-label" style="font-size:10px; color:#10b981;" title="Model 6: Major Downtrend Reversal Bottom (🚀 Major Bottom) threshold % (Empirical Default: 50%)">🚀Maj-B<input type="number" id="cfg_thr_maj_dt_low" value="50" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('maj_dt_low')" oninput="onModelThreshInput('maj_dt_low')"></span>
        <span class="cfg-label" style="font-size:10px; color:#34d399;" title="Model 7: Bullish Higher-Low Floor (🛡️ HL Floor) threshold % (Empirical Default: 55%)">🛡️HL-F<input type="number" id="cfg_thr_hl_floor" value="55" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('hl_floor')" oninput="onModelThreshInput('hl_floor')"></span>
        <span class="cfg-label" style="font-size:10px; color:#f43f5e;" title="Model 8: Bearish Lower-Low Ceiling (🧱 LL Ceiling) threshold % (Empirical Default: 55%)">🧱LL-C<input type="number" id="cfg_thr_ll_ceiling" value="55" min="20" max="90" step="1" class="ma-span-input" style="width:36px;" onchange="onModelThreshInput('ll_ceiling')" oninput="onModelThreshInput('ll_ceiling')"></span>
      </div>
      <span class="cfg-label" title="Display the lowest intrabar price that classifies a Pivot High and the highest intrabar price that classifies a Pivot Low">
        <input type="checkbox" id="cfg_pivot_intrabar_price" checked onchange="renderEPMarkers()">🎯 Intrabar Trigger $
      </span>
      <span class="cfg-label" title="Auto-hide pivot marker text when zoomed out showing more candles (&gt;70 candles) to keep chart clean. Only shows full text when zoomed in.">
        <input type="checkbox" id="cfg_pivot_zoom_text" checked onchange="onPivotZoomTextToggle()">🔍 Text Only When Zoomed In
      </span>
      <span class="cfg-label" title="Switch between V3 Baseline (Daily OHLCV) and V4 Enhanced (B1–B5: Swings, 60D AVWAP, SPY/QQQ RS Sync, Weekly W-FRI, 5m Sub-Model A+, Inverse-RSI & Isotonic Calibration)">
        🤖 Model:
        <select id="cfg_pivot_model_ver" onchange="onPivotModelVerChange()" style="background:#131b2b; color:#38bdf8; border:1px solid #26354d; border-radius:4px; padding:1px 5px; font-size:11px; font-weight:700;">
          <option value="v3">V3 Current (Baseline)</option>
          <option value="v4">V4 Enhanced (B1–B5 + Inv-RSI)</option>
          <option value="wickless">⚡ Wickless (Intrabar Touch)</option>
          <option value="trendlab">🎯 TrendLab Pine Swings (ML Causal)</option>
        </select>
      </span>
      <button class="btn" id="btn_test_wl_sound" onclick="testSpecialWicklessSound()" title="Play special real-time Wickless Pivot audio alert chime" style="background:rgba(245,158,11,0.18); border:1px solid rgba(245,158,11,0.45); color:#fbbf24; font-size:10px; font-weight:700; padding:2px 7px; border-radius:4px;">
        🎵 Test WL Sound
      </button>
      <button class="btn" onclick="openWicklessLogModal()" title="View Documented Real-Time Wickless Detections Log (CSV)" style="background:rgba(56,189,248,0.18); border:1px solid rgba(56,189,248,0.45); color:#38bdf8; font-size:10px; font-weight:700; padding:2px 7px; border-radius:4px;">
        📁 WL Log
      </button>

      <label class="cfg-label" title="Enable/disable Gmail notifications when a futures ticker (NQ, GC, CL, BTC, SI) detects a new Wickless ML Pivot" style="background:rgba(192,132,252,0.12); border:1px solid rgba(192,132,252,0.35); padding:2px 6px; border-radius:4px; color:#c084fc; font-weight:700;">
        <input type="checkbox" id="cfg_futures_pivot_email" checked onchange="toggleFuturesPivotEmail(this.checked)">📧 Futures Pivot Emails
      </label>
      <label class="cfg-label" title="Enable/disable Gmail notifications when a stock or ETF detects a new ML Pivot High or Pivot Low" style="background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.35); padding:2px 6px; border-radius:4px; color:#38bdf8; font-weight:700;">
        <input type="checkbox" id="cfg_stock_pivot_email" onchange="toggleStockPivotEmail(this.checked)">📧 Stock Pivot Emails
      </label>

      <div style="display:flex; align-items:center; gap:6px; border-left:1px solid #26354d; padding-left:10px;">
        <label class="cfg-label"><input type="checkbox" id="cfg_larsson" checked onchange="updateIndicatorVisibility()"><span class="swatch" style="background:linear-gradient(90deg,#eab308,#38bdf8);"></span><strong>Larsson Line</strong></label>
        <span style="color:var(--muted); font-size:10px;">Fastest EMA:</span>
        <input type="number" id="cfg_larsson_span" value="32" min="5" max="90" style="width:46px; background:#131b2b; color:#fff; border:1px solid #26354d; border-radius:4px; padding:2px 4px; font-size:11px;" onchange="reloadChart()">
        <span id="lbl_larsson_spans" style="color:var(--muted); font-size:10px;">(32, 35, 50, 58)</span>
      </div>
    </div>

    <!-- Interactive Drawing Toolbar -->
    <div class="floating-bar" id="draw_bar" style="display:none; background:#0d1422;">
      <span style="font-weight:700; color:#94a3b8;">Drawing Tools:</span>
      <button class="btn active" id="dtool_cursor" onclick="setDrawTool('cursor')">🖱️ Cursor</button>
      <button class="btn" id="dtool_line" onclick="setDrawTool('line')">📏 Trendline</button>
      <button class="btn" id="dtool_ray" onclick="setDrawTool('ray')">↗️ Ray</button>
      <button class="btn" id="dtool_hline" onclick="setDrawTool('hline')">➖ Horiz Line</button>
      <button class="btn" id="dtool_box" onclick="setDrawTool('box')">▭ Box / Base</button>
      <button class="btn" id="dtool_fib" onclick="setDrawTool('fib')">🌀 Fib Retrace</button>
      <button class="btn" id="dtool_measure" onclick="setDrawTool('measure')">📐 % Measure</button>
      <button class="btn" onclick="undoLastDrawing()">↩️ Undo</button>
      <button class="btn" onclick="clearAllDrawings()" style="color:#f87171;">🗑️ Clear All</button>
    </div>

    <!-- Chart Canvas Stage -->
    <div class="chart-stage">
      <div id="chart_tv"></div>
      <svg id="larsson_ribbon_svg"></svg>
      <canvas id="draw_canvas"></canvas>
      <button class="btn" id="btn_stage_fullscreen" onclick="toggleFullscreenChart()" title="Enlarge chart to full width (or press Esc to restore)" style="position:absolute; top:8px; left:10px; z-index:25; padding:3px 8px; font-size:11px; font-weight:800; background:rgba(13,21,36,0.88); border:1px solid rgba(56,189,248,0.5); color:#38bdf8; backdrop-filter:blur(4px);">⛶ Enlarge</button>
      <div id="stage_ml_hover_badge" style="display:none; position:absolute; top:8px; left:95px; z-index:25; padding:3px 8px; font-size:11px; font-weight:800; background:rgba(13,21,36,0.92); border:1px solid #38bdf8; color:#38bdf8; border-radius:4px; backdrop-filter:blur(4px); pointer-events:none; box-shadow:0 2px 8px rgba(0,0,0,0.5);"></div>
    </div>
    </div> <!-- end chart_view_container -->

    <!-- Dedicated Full Center-Window ML Pivot Alerts View -->
    <div id="center_alerts_view" style="display:none; flex-direction:column; flex:1; min-height:0; overflow-y:auto; background:#080c14; padding:16px; gap:14px;">
      <!-- Alerts Header Stats & Controls -->
      <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; padding:12px 16px; background:#0b111e; border:1px solid #1e293b; border-radius:8px;">
        <div style="display:flex; align-items:center; gap:12px; flex-wrap:wrap;">
          <div style="display:flex; align-items:center; gap:8px;">
            <span style="font-size:15px; font-weight:900; color:#fbbf24;">🚨 REAL-TIME ML PIVOT ALERTS</span>
            <span id="center_alerts_total_badge" style="font-size:11px; font-weight:800; padding:2px 8px; border-radius:12px; background:rgba(244,63,94,0.22); color:#fb7185; border:1px solid rgba(244,63,94,0.45);">0 Active</span>
          </div>
          <div style="display:flex; gap:6px; font-size:11px; color:#94a3b8;">
            <span id="center_alerts_fut_badge" style="padding:2px 6px; border-radius:4px; background:#162032; border:1px solid #26354d;">0 Futures</span>
            <span id="center_alerts_eq_badge" style="padding:2px 6px; border-radius:4px; background:#162032; border:1px solid #26354d;">0 Equities</span>
            <span id="center_alerts_hi_badge" style="padding:2px 6px; border-radius:4px; background:rgba(244,63,94,0.12); color:#fda4af; border:1px solid rgba(244,63,94,0.3);">0 Highs</span>
            <span id="center_alerts_lo_badge" style="padding:2px 6px; border-radius:4px; background:rgba(16,185,129,0.12); color:#6ee7b7; border:1px solid rgba(16,185,129,0.3);">0 Lows</span>
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:8px;">
          <button class="btn" id="btn_center_alert_audio" onclick="toggleTwsAlertAudio()" style="padding:4px 10px; font-size:11px; font-weight:700;">🔊 Audio ON</button>
          <button class="btn" onclick="clearTwsPivotAlerts()" style="padding:4px 10px; font-size:11px; font-weight:700; color:#fca5a5; border-color:rgba(239,68,68,0.35);">✕ Clear All</button>
          <button class="btn btn-emerald" onclick="switchCenterView('chart')" style="padding:4px 12px; font-size:11px; font-weight:800;">📈 Back to Chart</button>
        </div>
      </div>

      <!-- Filter Controls Strip -->
      <div style="display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap;">
        <div style="display:flex; align-items:center; gap:8px;">
          <input type="text" id="center_alerts_search" class="search-input" placeholder="Search alert symbol, setup, or plan..." style="width:260px;" oninput="renderCenterAlertsView()">
          <select id="center_alerts_filter" onchange="renderCenterAlertsView()" style="background:#0f172a; color:#cbd5e1; border:1px solid #334155; padding:6px 10px; border-radius:6px; font-size:11px;">
            <option value="all">All Alerts</option>
            <option value="futures">Futures Only (NQ / GC / CL / BTC)</option>
            <option value="stocks">Equities Only</option>
            <option value="high">Pivot Highs / Short Setups</option>
            <option value="low">Pivot Lows / Long Setups</option>
          </select>
        </div>
        <div style="font-size:11px; color:#64748b;">
          Clicking any alert row opens its candlestick chart and trade plan levels.
        </div>
      </div>

      <!-- Alerts Grid / Table -->
      <div id="center_alerts_table_wrap" style="background:#0b111e; border:1px solid #1e293b; border-radius:8px; overflow:hidden;"></div>
    </div>
  </main>

  <!-- RIGHT PANE: TOGGLEABLE PERFORMANCE & ASSET INFO PANEL -->
  <aside class="right-pane" id="info_panel">

    <!-- 1. Watchlist Item Notes & Color Flag Card -->
    <div class="info-card">
      <div class="card-title">
        <span>📌 Watchlist Status & Notes</span>
        <span id="info_wl_membership" style="font-size:10px; color:#38bdf8;"></span>
      </div>
      <div style="display:flex; align-items:center; justify-content:space-between; gap:6px;">
        <span style="color:#94a3b8; font-size:11px;">Color Flag:</span>
        <div style="display:flex; gap:6px;">
          <button class="icon-btn" onclick="setItemFlag('none')" title="Clear Flag">⚪</button>
          <button class="icon-btn" onclick="setItemFlag('green')" title="Green Flag (Focus)">🟢</button>
          <button class="icon-btn" onclick="setItemFlag('amber')" title="Amber Flag (Stalking)">🟡</button>
          <button class="icon-btn" onclick="setItemFlag('red')" title="Red Flag (Alert)">🔴</button>
          <button class="icon-btn" onclick="setItemFlag('blue')" title="Blue Flag (Benchmark)">🔵</button>
          <button class="icon-btn" onclick="setItemFlag('purple')" title="Purple Flag (Thematic)">🟣</button>
        </div>
      </div>
      <textarea id="info_item_notes" rows="2" placeholder="Add trading notes, trigger levels, or thesis for this symbol..." style="width:100%; background:#0b1019; border:1px solid #1e293b; color:#e2e8f0; padding:6px; border-radius:5px; font-size:11px; resize:vertical;" onchange="saveItemNotes()"></textarea>
    </div>

    <!-- 1B. NQ / GC Intraday (5m / 15m / 1h / 4h) ML Pivot Telemetry Card -->
    <div class="info-card" id="nq_intraday_trade_card" style="display:none; flex-direction:column; gap:6px; border-color:rgba(251,191,36,0.45); background:linear-gradient(180deg, rgba(15,23,42,0.96), rgba(11,16,25,0.98));">
      <div class="card-title">
        <span id="nq_intraday_card_title" style="color:#fbbf24;">⚡ NQ Intraday (5m / 15m / 1h / 4h) ML Pivot Telemetry</span>
        <span class="rs-badge" id="nq_intraday_active_badge" style="background:rgba(56,189,248,0.18); color:#38bdf8; border:1px solid #38bdf8;">ML PIVOT TELEMETRY</span>
      </div>
      <div id="nq_intraday_tf_strip" style="display:grid; grid-template-columns:repeat(4, 1fr); gap:5px;"></div>
      <div id="nq_intraday_plan_box" style="background:#080c14; border:1px solid #1e2d45; border-radius:6px; padding:8px; display:flex; flex-direction:column; gap:4px; font-size:11px;"></div>
    </div>

    <!-- 2. Universal 6-Model Structural & Major Reversal Swing-Pivot Suite Card -->
    <div class="info-card" id="ml_exhaustion_card" style="border-color:rgba(56,189,248,0.3);">
      <div class="card-title">
        <span>🤖 6-Model Structural & Reversal Suite</span>
        <span class="rs-badge" id="exh_status_badge">--</span>
      </div>
      <div style="display:grid; grid-template-columns:repeat(4, 1fr); gap:5px;">
        <div class="perf-cell" title="Model 1: Uptrend Pivot High (Climax / Exhaustion Top)">
          <div class="k" style="color:#fb923c;">🔥 UT HIGH</div>
          <div class="v" id="exh_curr_val">--</div>
          <div style="font-size:9px; color:#64748b;" id="exh_5d_val">5D: --</div>
        </div>
        <div class="perf-cell" title="Model 2: Uptrend Pivot Low (Pullback Support / Reclaim)">
          <div class="k" style="color:#38bdf8;">💎 UT LOW</div>
          <div class="v" id="piv_ut_low_val">--</div>
          <div style="font-size:9px; color:#64748b;" id="piv_ut_low_5d">5D: --</div>
        </div>
        <div class="perf-cell" title="Model 3: Downtrend Pivot High (Bear-Rally Rejection)">
          <div class="k" style="color:#c084fc;">🔻 DT HIGH</div>
          <div class="v" id="piv_dt_high_val">--</div>
          <div style="font-size:9px; color:#64748b;" id="piv_dt_high_5d">5D: --</div>
        </div>
        <div class="perf-cell" title="Model 4: Downtrend Pivot Low (Capitulation Washout Bottom)">
          <div class="k" style="color:#4ade80;">🟢 DT LOW</div>
          <div class="v" id="piv_dt_low_val">--</div>
          <div style="font-size:9px; color:#64748b;" id="piv_dt_low_5d">5D: --</div>
        </div>
      </div>
      <div style="display:grid; grid-template-columns:repeat(2, 1fr); gap:5px;">
        <div class="perf-cell" style="border-color:rgba(251,191,36,0.35);" title="Model 5: Major Uptrend Reversal High (Primary Trend Top -> Breakdown)">
          <div class="k" style="color:#fbbf24;">👑 MAJOR UT TOP</div>
          <div class="v" id="piv_maj_ut_top_val">--</div>
          <div style="font-size:9px; color:#64748b;" id="piv_maj_ut_top_5d">5D: --</div>
        </div>
        <div class="perf-cell" style="border-color:rgba(16,185,129,0.35);" title="Model 6: Major Downtrend Reversal Low (Primary Trend Bottom -> Turnaround)">
          <div class="k" style="color:#10b981;">🚀 MAJOR DT BOTTOM</div>
          <div class="v" id="piv_maj_dt_low_val">--</div>
          <div style="font-size:9px; color:#64748b;" id="piv_maj_dt_low_5d">5D: --</div>
        </div>
      </div>
      <div style="display:none;" id="exh_20d_val">--</div>
      <div style="width:100%; height:6px; background:#0b1019; border-radius:3px; overflow:hidden; border:1px solid #1e293b;">
        <div id="exh_progress_bar" style="height:100%; width:0%; background:#10b981; transition:width 0.25s;"></div>
      </div>
      <div id="exh_action_banner" style="font-size:11px; font-weight:700; padding:5px 8px; border-radius:5px; background:#0b1019; text-align:center;">--</div>
      <div style="border-top:1px solid #1e293b; padding-top:5px;">
        <div class="kv-row"><span class="k">UT High (Stretch / Reversal):</span><span class="v" id="exh_submodels_row">--</span></div>
        <div class="kv-row"><span class="k">Latest Pivot Intrabar Trigger:</span><span class="v" id="exh_intrabar_trig_row" style="color:#fbbf24;">--</span></div>
        <div class="kv-row"><span class="k">RSI-14 (At High / At Low):</span><span class="v" id="exh_rsi_row">--</span></div>
        <div class="kv-row"><span class="k">High Stretch (10E / 20E / 50S ADR):</span><span class="v" id="exh_adr_stretch">--</span></div>
        <div class="kv-row"><span class="k">Wicks (Upper / Lower) & RVOL:</span><span class="v" id="exh_wick_rvol">--</span></div>
        <div class="kv-row"><span class="k">Multi-Wave Divergence:</span><span class="v" id="exh_consec_div">--</span></div>
        <div class="kv-row"><span class="k">Primary Trend & Leg Excursion:</span><span class="v" id="exh_anchor_mode" style="color:#38bdf8;">--</span></div>
      </div>
    </div>

    <!-- 2b. DC Volatility Contraction Card (DCLadderKernelV7) -->
    <div class="info-card" id="dc_contraction_card" style="display:none; border-color:rgba(52,211,153,0.35);">
      <div class="card-title">
        <span>🌀 DC Volatility Contraction</span>
        <span class="rs-badge" id="contr_status_badge" style="background:#064e3b; color:#34d399; border:1px solid rgba(52,211,153,0.4);">ACTIVE</span>
      </div>
      <div style="font-size:11px; font-weight:700; color:#f8fafc; margin-bottom:4px;" id="contr_title">--</div>
      <div style="font-size:10px; color:#94a3b8; line-height:1.4; margin-bottom:6px;" id="contr_detail">--</div>
      <div style="display:grid; grid-template-columns:repeat(3, 1fr); gap:5px;">
        <div class="perf-cell" title="Maximum Contraction Ratio">
          <div class="k">MAX RATIO</div>
          <div class="v" id="contr_ratio_val" style="color:#34d399;">--</div>
        </div>
        <div class="perf-cell" title="Contraction Age in Trading Days">
          <div class="k">AGE</div>
          <div class="v" id="contr_age_val" style="color:#38bdf8;">--</div>
        </div>
        <div class="perf-cell" title="Pattern Consolidation Box Range">
          <div class="k">BOX RANGE</div>
          <div class="v" id="contr_box_val" style="font-size:9.5px; color:#cbd5e1;">--</div>
        </div>
      </div>
    </div>

    <!-- 3. Multi-Timeframe Performance Matrix -->
    <div class="info-card">
      <div class="card-title">
        <span id="perf_card_title">📊 Performance & Relative Strength</span>
        <span class="rs-badge elite" id="info_rs_badge">RS --</span>
      </div>
      <div class="perf-grid">
        <div class="perf-cell"><div class="k">1D</div><div class="v" id="pf_1d">--</div></div>
        <div class="perf-cell"><div class="k">1W</div><div class="v" id="pf_1w">--</div></div>
        <div class="perf-cell"><div class="k">3W</div><div class="v" id="pf_3w">--</div></div>
        <div class="perf-cell"><div class="k">1M</div><div class="v" id="pf_1m">--</div></div>
        <div class="perf-cell"><div class="k">3M</div><div class="v" id="pf_3m">--</div></div>
        <div class="perf-cell"><div class="k">6M</div><div class="v" id="pf_6m">--</div></div>
        <div class="perf-cell"><div class="k">YTD</div><div class="v" id="pf_ytd">--</div></div>
        <div class="perf-cell"><div class="k">ADR %</div><div class="v neu" id="pf_adr">--</div></div>
      </div>
      <div style="margin-top:4px; border-top:1px solid #1e293b; padding-top:6px;">
        <div class="kv-row"><span class="k">Alpha vs SPY (1M / 3M / 1Y):</span><span class="v" id="pf_alpha_spy">--</span></div>
        <div class="kv-row"><span class="k">Alpha vs QQQ (3M):</span><span class="v" id="pf_alpha_qqq">--</span></div>
        <div class="kv-row"><span class="k">52W High / Distance:</span><span class="v" id="pf_52w_hi">--</span></div>
        <div class="kv-row"><span class="k">20D Avg Dollar Vol:</span><span class="v" id="pf_dvol">--</span></div>
        <div class="kv-row"><span class="k">Trend / MA Alignment:</span><span class="v" id="pf_stage2">--</span></div>
        <div class="kv-row"><span class="k">Dist from 10 EMA / 21 EMA / 50 SMA:</span><span class="v" id="pf_ma_dists">--</span></div>
        <div class="kv-row"><span class="k">50 SMA Extension (ATR Multiple):</span><span class="v" id="pf_ext_sma50_adr">--</span></div>
      </div>
    </div>

    <!-- 4. Ratio Side-by-Side Comparison Card (Visible in Ratio Mode) -->
    <div class="info-card" id="ratio_compare_card" style="display:none; border-color:rgba(168,85,247,0.4);">
      <div class="card-title">
        <span>⚖️ Ratio Leg Breakdown (Part A vs Part B)</span>
      </div>
      <div id="ratio_compare_body" style="display:flex; flex-direction:column; gap:6px;"></div>
    </div>

    <!-- 5. Recent Strong EP Events Card -->
    <div class="info-card" id="ep_events_card">
      <div class="card-title">
        <span>⚡ Recent Strong EP Events</span>
        <span id="ep_card_count" style="color:#34d399;">0</span>
      </div>
      <div id="ep_events_list" style="display:flex; flex-direction:column; gap:6px; max-height:240px; overflow-y:auto;"></div>
    </div>

    <!-- 6. Sector & Theme Context + Clickable Constituents -->
    <div class="info-card">
      <div class="card-title">
        <span>🏛️ Sector & Theme Leadership</span>
      </div>
      <div id="group_context_body" style="display:flex; flex-direction:column; gap:8px;"></div>
      <div style="border-top:1px solid #1e293b; padding-top:6px;">
        <div style="font-size:10px; font-weight:700; color:#94a3b8; margin-bottom:5px; text-transform:uppercase;">Top Liquid Leaders (Click to View Chart)</div>
        <div id="constituents_list" style="display:flex; flex-direction:column; gap:4px; max-height:230px; overflow-y:auto;"></div>
      </div>
    </div>

  </aside>
</div>

<!-- UNIVERSAL ASSET CHOOSER MODAL (Select Part A or Part B from Stocks, SPDR ETFs, Sectors, or Themes) -->
<div class="modal-backdrop" id="asset_modal" onclick="if(event.target.id==='asset_modal') closeAssetModal()">
  <div class="modal-box">
    <div class="modal-top">
      <div style="font-size:14px; font-weight:800; color:#fff;" id="modal_picker_title">Select Asset</div>
      <button class="btn" onclick="closeAssetModal()">✕ Close</button>
    </div>
    <div class="modal-tabs">
      <button class="btn active" id="mtab_all" onclick="setModalCategory('all')">All Assets</button>
      <button class="btn" id="mtab_etf" onclick="setModalCategory('etf')">🏛️ SPDR & Sector ETFs</button>
      <button class="btn" id="mtab_sector" onclick="setModalCategory('sector')">🏭 Sectors (154)</button>
      <button class="btn" id="mtab_theme" onclick="setModalCategory('theme')">🔥 Themes (187)</button>
      <button class="btn" id="mtab_stock" onclick="setModalCategory('stock')">📈 Universe Stocks</button>
    </div>
    <div style="padding:10px 14px; background:#0b1019; border-bottom:1px solid var(--border);">
      <input type="text" id="modal_search_input" class="search-input" placeholder="Type symbol (e.g. NVDA, XBI, SMH) or Sector/Theme name (e.g. Biotechnology, AI)..." oninput="renderModalResults()">
    </div>
    <div class="modal-list" id="modal_results_list"></div>
  </div>
</div>

<!-- REAL-TIME WICKLESS PIVOT DETECTION LOG MODAL -->
<div class="modal-backdrop" id="wickless_log_modal" style="display:none;" onclick="if(event.target.id==='wickless_log_modal') closeWicklessLogModal()">
  <div class="modal-box" style="max-width:980px; max-height:85vh; display:flex; flex-direction:column;">
    <div class="modal-top">
      <div style="display:flex; align-items:center; gap:8px;">
        <span style="font-size:16px;">⚡</span>
        <div>
          <div style="font-size:14px; font-weight:800; color:#fbbf24;">Documented Real-Time Wickless Pivot Detections</div>
          <div style="font-size:10px; color:#94a3b8;">Persisted to <code>data/futures_wickless_pivot_detections.csv</code> and <code>logs/futures_wickless_pivots.log</code></div>
        </div>
      </div>
      <div style="display:flex; align-items:center; gap:6px;">
        <button class="btn btn-sm" onclick="testSpecialWicklessSound()" title="Test audio alert">🎵 Test Sound</button>
        <button class="btn btn-sm" onclick="loadWicklessLogData()" title="Refresh log from CSV">🔄 Refresh</button>
        <button class="btn btn-sm" onclick="closeWicklessLogModal()">✕ Close</button>
      </div>
    </div>
    <div style="padding:10px 14px; background:#0b1019; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; font-size:11px;">
      <span id="wl_log_summary_text" style="color:#cbd5e1;">Loading documented detections...</span>
      <span style="color:#64748b; font-size:10px;">Exact real-time timestamp &amp; price level recorded at extreme touch</span>
    </div>
    <div class="modal-list" id="wl_log_table_container" style="flex:1; overflow-y:auto; padding:0;"></div>
  </div>
</div>

<!-- Floating Real-Time Wickless Toast Notifications Container -->
<div id="wickless_toast_container" style="position:fixed; bottom:20px; right:20px; z-index:999999; display:flex; flex-direction:column-reverse; gap:8px; pointer-events:none; max-width:440px;"></div>

<script>
// ============================================================================
// Application State
// ============================================================================
let catalogData = { etfs: [], sectors: [], themes: [], stocks: [], counts: {} };
let watchlistsState = { active_group_id: '', groups: [] };
let leftTab = 'watchlists';
let explorerCategory = 'etf';

let partA = 'XBI';
let partB = '';
let isRatioMode = false;
let historyWindow = '2y';
let chartInterval = '1d';
let selectedNqCardTf = '15m';
let nqTradePlanPriceLines = [];

let currentChartData = null;
let modalTargetLeg = 'a'; // 'a' or 'b'
let modalCategory = 'all';

// LightweightCharts references
let chart = null;
let candleSeries = null;
let volumeSeries = null;
let volMa20Series = null;
let ema8Series = null;
let ema10Series = null;
let ema20Series = null;
let ema21Series = null;
let sma50Series = null;
let sma200Series = null;
let larssonFastSeries = null;
let larssonSlowSeries = null;
let rsLineSeries = null;
let rsMaSeries = null;

// Drawing tool state
let drawTool = 'cursor';
let drawings = [];
let isDrawing = false;
let currentDrawing = null;

const PIVOT_MODEL_KEYS = ['ut_high', 'ut_low', 'dt_high', 'dt_low', 'maj_ut_top', 'maj_dt_low', 'hl_floor', 'll_ceiling'];
const DEFAULT_PIVOT_THRESHOLDS = {
  ut_high: 55,
  ut_low: 45,
  dt_high: 55,
  dt_low: 50,
  maj_ut_top: 50,
  maj_dt_low: 50,
  hl_floor: 55,
  ll_ceiling: 55,
};
let savedManualModelThresholds = { ...DEFAULT_PIVOT_THRESHOLDS };
let lastMasterClimaxVal = '50';
let twsThreshSyncTimer = null;

function computeVolAdaptiveThresholds(adrPct, atrRatio = 1.0) {
  let adr = parseFloat(adrPct);
  if (isNaN(adr) || adr <= 0) adr = 3.5;
  adr = Math.max(0.5, Math.min(15.0, adr));
  let ar = parseFloat(atrRatio);
  if (isNaN(ar) || ar <= 0) ar = 1.0;
  const bump = ar > 1.20 ? 3.0 : 0.0;

  const clip = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const thrTop = clip(Math.round(46.0 + 2.5 * adr + bump), 48, 65);
  const thrUtLow = clip(Math.round(53.0 - 1.5 * adr), 42, 50);
  const thrDtLow = ar > 1.20 ? 58 : clip(Math.round(56.0 - 1.0 * adr), 45, 55);
  const thrMajTop = clip(Math.round(43.0 + 1.8 * adr + bump), 45, 58);
  const thrMajBot = ar > 1.20 ? 58 : clip(Math.round(55.0 - 1.2 * adr), 45, 55);
  const thrHlFloor = clip(Math.round(50.0 + 1.2 * (adr - 3.0)), 45, 62);
  const thrLlCeil = clip(Math.round(52.0 + 1.5 * (adr - 3.0) + (ar > 1.2 ? 1.5 : 0)), 48, 65);

  return {
    ut_high: thrTop,
    ut_low: thrUtLow,
    dt_high: thrTop,
    dt_low: thrDtLow,
    maj_ut_top: thrMajTop,
    maj_dt_low: thrMajBot,
    hl_floor: thrHlFloor,
    ll_ceiling: thrLlCeil,
  };
}

function getManualModelThresholdsFromUI() {
  const out = {};
  PIVOT_MODEL_KEYS.forEach(k => {
    const el = document.getElementById(`cfg_thr_${k}`);
    const v = el ? parseFloat(el.value) : NaN;
    out[k] = !isNaN(v) ? Math.max(20, Math.min(90, v)) : DEFAULT_PIVOT_THRESHOLDS[k];
  });
  return out;
}

function setModelThresholdInputsUI(thrMap, isAuto = false) {
  PIVOT_MODEL_KEYS.forEach(k => {
    const el = document.getElementById(`cfg_thr_${k}`);
    if (el && thrMap[k] !== undefined) {
      el.value = Math.round(Number(thrMap[k]));
      el.style.borderColor = isAuto ? 'rgba(56,189,248,0.65)' : '#26354d';
      el.style.color = isAuto ? '#38bdf8' : '#fff';
    }
  });
}

function getEffectivePivotThresholds(exhOverride, pfOverride) {
  const autoEl = document.getElementById('cfg_auto_vol_thresh');
  const isAuto = !!(autoEl && autoEl.checked);
  const exh = exhOverride || (currentChartData && currentChartData.exhaustion) || {};
  const pf = pfOverride || (currentChartData && currentChartData.performance) || {};
  const regLbl = document.getElementById('lbl_auto_vol_regime');

  if (isAuto) {
    const adr = exh.adr_pct !== undefined ? exh.adr_pct : (pf.adr_pct !== undefined ? pf.adr_pct : 3.5);
    const ar = exh.atr_ratio !== undefined ? exh.atr_ratio : 1.0;
    const autoMap = exh.auto_thresholds || computeVolAdaptiveThresholds(adr, ar);
    setModelThresholdInputsUI(autoMap, true);
    if (regLbl) {
      const volTag = adr < 2.5 ? 'LowVol' : (adr < 4.5 ? 'MedVol' : (adr < 6.5 ? 'HighVol' : 'UltraVol'));
      regLbl.textContent = `(${volTag} ${Number(adr).toFixed(1)}%${ar > 1.2 ? '·🔥Exp' : ''})`;
    }
    return autoMap;
  }

  if (regLbl) regLbl.textContent = '';
  const masterEl = document.getElementById('cfg_climax_thresh');
  if (masterEl && String(masterEl.value) !== lastMasterClimaxVal) {
    lastMasterClimaxVal = String(masterEl.value);
    const mVal = Math.max(20, Math.min(90, parseFloat(masterEl.value) || 50));
    PIVOT_MODEL_KEYS.forEach(k => {
      const el = document.getElementById(`cfg_thr_${k}`);
      if (el) {
        el.value = mVal;
        el.style.borderColor = '#26354d';
        el.style.color = '#fff';
      }
      savedManualModelThresholds[k] = mVal;
    });
  }
  return getManualModelThresholdsFromUI();
}

function scheduleTwsThresholdSync() {
  if (!twsLiveState || !twsLiveState.enabled) return;
  clearTimeout(twsThreshSyncTimer);
  twsThreshSyncTimer = setTimeout(() => {
    triggerTwsPollNow();
  }, 250);
}

function onMasterClimaxThreshChange() {
  const masterEl = document.getElementById('cfg_climax_thresh');
  const mVal = masterEl ? Math.max(20, Math.min(90, parseFloat(masterEl.value) || 50)) : 50;
  lastMasterClimaxVal = String(masterEl ? masterEl.value : mVal);
  const autoEl = document.getElementById('cfg_auto_vol_thresh');
  if (autoEl && autoEl.checked) {
    autoEl.checked = false;
    try { localStorage.setItem('ep_wl_auto_vol_thresh', '0'); } catch (e) {}
  }
  PIVOT_MODEL_KEYS.forEach(k => {
    savedManualModelThresholds[k] = mVal;
  });
  setModelThresholdInputsUI(savedManualModelThresholds, false);
  try {
    localStorage.setItem('ep_wl_climax_thresh', String(mVal));
    localStorage.setItem('ep_wl_model_thresholds', JSON.stringify(savedManualModelThresholds));
  } catch (e) {}
  renderEPMarkers();
  if (currentChartData) renderInfoPanel(currentChartData);
  renderWatchlistItems();
  scheduleTwsThresholdSync();
}

function onModelThreshInput(modelKey) {
  const autoEl = document.getElementById('cfg_auto_vol_thresh');
  if (autoEl && autoEl.checked) {
    autoEl.checked = false;
    try { localStorage.setItem('ep_wl_auto_vol_thresh', '0'); } catch (e) {}
  }
  const el = document.getElementById(`cfg_thr_${modelKey}`);
  if (el) {
    el.style.borderColor = '#26354d';
    el.style.color = '#fff';
  }
  savedManualModelThresholds = getManualModelThresholdsFromUI();
  try {
    localStorage.setItem('ep_wl_model_thresholds', JSON.stringify(savedManualModelThresholds));
  } catch (e) {}
  renderEPMarkers();
  if (currentChartData) renderInfoPanel(currentChartData);
  renderWatchlistItems();
  scheduleTwsThresholdSync();
}

function onAutoVolThreshChange() {
  const autoEl = document.getElementById('cfg_auto_vol_thresh');
  const isAuto = !!(autoEl && autoEl.checked);
  try {
    localStorage.setItem('ep_wl_auto_vol_thresh', isAuto ? '1' : '0');
  } catch (e) {}
  if (!isAuto) {
    setModelThresholdInputsUI(savedManualModelThresholds, false);
  }
  renderEPMarkers();
  if (currentChartData) renderInfoPanel(currentChartData);
  renderWatchlistItems();
  scheduleTwsThresholdSync();
}

// ============================================================================
// Initialization & Data Fetching
// ============================================================================
function restoreSavedChartSettings() {
  let s = window.SERVER_CHART_SETTINGS || {};
  try {
    const ls = JSON.parse(localStorage.getItem('watchlist_chart_settings') || 'null');
    if (ls && typeof ls === 'object') {
      s = Object.assign({}, s, ls);
    }
  } catch (e) {}

  // 1. Indicators visibility
  if (Array.isArray(s.ema_visible)) {
    ['cfg_ema8', 'cfg_ema10', 'cfg_ema20', 'cfg_ema21'].forEach((id, i) => {
      const el = document.getElementById(id);
      if (el && s.ema_visible[i] !== undefined) el.checked = !!s.ema_visible[i];
    });
  }
  if (Array.isArray(s.sma_visible)) {
    ['cfg_sma50', 'cfg_sma200'].forEach((id, i) => {
      const el = document.getElementById(id);
      if (el && s.sma_visible[i] !== undefined) el.checked = !!s.sma_visible[i];
    });
  }
  if (s.volume_visible !== undefined) {
    const el = document.getElementById('cfg_volume');
    if (el) el.checked = !!s.volume_visible;
  }
  if (s.rs_line_visible !== undefined) {
    const el = document.getElementById('cfg_rs_line');
    if (el) el.checked = !!s.rs_line_visible;
  }
  if (s.larsson_visible !== undefined) {
    const el = document.getElementById('cfg_larsson');
    if (el) el.checked = !!s.larsson_visible;
  }
  if (s.larsson_span !== undefined) {
    const el = document.getElementById('cfg_larsson_span');
    if (el) el.value = s.larsson_span;
  }

  // 2. MA Spans
  if (Array.isArray(s.ema_spans) && s.ema_spans.length === 4) {
    s.ema_spans.forEach((v, i) => {
      const el = document.getElementById(`cfg_ema_span_${i}`);
      if (el && Number(v) >= 2) el.value = Number(v);
    });
  }
  if (Array.isArray(s.sma_spans) && s.sma_spans.length === 2) {
    s.sma_spans.forEach((v, i) => {
      const el = document.getElementById(`cfg_sma_span_${i}`);
      if (el && Number(v) >= 2) el.value = Number(v);
    });
  }

  // 3. Markers visibility
  if (s.ep_markers_visible !== undefined) {
    const el = document.getElementById('cfg_ep_markers');
    if (el) el.checked = !!s.ep_markers_visible;
  }
  if (s.climax_markers_visible !== undefined) {
    const el = document.getElementById('cfg_climax_markers');
    if (el) el.checked = !!s.climax_markers_visible;
  }
  if (s.pivot_low_markers_visible !== undefined) {
    const el = document.getElementById('cfg_pivot_low_markers');
    if (el) el.checked = !!s.pivot_low_markers_visible;
  }
  if (s.major_rev_markers_visible !== undefined) {
    const el = document.getElementById('cfg_major_rev_markers');
    if (el) el.checked = !!s.major_rev_markers_visible;
  }
  if (s.hl_floor_markers_visible !== undefined) {
    const el = document.getElementById('cfg_hl_floor_markers');
    if (el) el.checked = !!s.hl_floor_markers_visible;
  }
  if (s.ll_ceiling_markers_visible !== undefined) {
    const el = document.getElementById('cfg_ll_ceiling_markers');
    if (el) el.checked = !!s.ll_ceiling_markers_visible;
  }
  if (s.pivot_intrabar_price_visible !== undefined) {
    const el = document.getElementById('cfg_pivot_intrabar_price');
    if (el) el.checked = !!s.pivot_intrabar_price_visible;
  }
  if (s.pivot_zoom_text_visible !== undefined) {
    const el = document.getElementById('cfg_pivot_zoom_text');
    if (el) el.checked = !!s.pivot_zoom_text_visible;
  }

  // 4. Thresholds
  if (s.climax_thresh !== undefined && !isNaN(Number(s.climax_thresh))) {
    const thEl = document.getElementById('cfg_climax_thresh');
    if (thEl) {
      thEl.value = Number(s.climax_thresh);
      lastMasterClimaxVal = String(s.climax_thresh);
    }
  }
  if (s.per_model_thresholds && typeof s.per_model_thresholds === 'object') {
    PIVOT_MODEL_KEYS.forEach(k => {
      const v = parseFloat(s.per_model_thresholds[k]);
      if (!isNaN(v) && v >= 20 && v <= 90) {
        savedManualModelThresholds[k] = v;
      }
    });
  }
  setModelThresholdInputsUI(savedManualModelThresholds, false);

  if (s.auto_vol_thresh !== undefined) {
    const autoEl = document.getElementById('cfg_auto_vol_thresh');
    if (autoEl) autoEl.checked = !!s.auto_vol_thresh;
  }

  // 5. Model version
  if (s.pivot_model_ver) {
    const mvEl = document.getElementById('cfg_pivot_model_ver');
    if (mvEl) mvEl.value = s.pivot_model_ver;
    if (s.pivot_model_ver === 'wickless') {
      futuresModelMode = 'wickless';
    }
  }
  if (s.futures_model_mode) {
    futuresModelMode = s.futures_model_mode;
  }

  // 6. Emails
  if (s.futures_pivot_email !== undefined) {
    const feEl = document.getElementById('cfg_futures_pivot_email');
    if (feEl) feEl.checked = !!s.futures_pivot_email;
  }
  if (s.stock_pivot_email !== undefined) {
    const seEl = document.getElementById('cfg_stock_pivot_email');
    if (seEl) seEl.checked = !!s.stock_pivot_email;
  }

  // 7. History window
  if (s.history_window) {
    historyWindow = s.history_window;
    ['3m', '6m', '1y', '2y', '5y', '10y', 'full'].forEach(w => {
      document.getElementById(`tf_${w}`)?.classList.toggle('active', (w === historyWindow || (w === 'full' && (historyWindow === 'max' || historyWindow === 'all'))));
    });
  }

  // Sync initial model mode to server
  const isWlInit = (futuresModelMode === 'wickless');
  fetch('/api/tws_live_poll', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      action: 'set',
      futures_model_mode: futuresModelMode,
      use_wickless: isWlInit,
    }),
  }).catch(() => {});
}

let _persistChartSettingsTimer = null;
function persistChartSettings() {
  const settings = {
    ema_visible: [
      document.getElementById('cfg_ema8')?.checked ?? false,
      document.getElementById('cfg_ema10')?.checked ?? true,
      document.getElementById('cfg_ema20')?.checked ?? true,
      document.getElementById('cfg_ema21')?.checked ?? false,
    ],
    ema_spans: getConfiguredEmaSpans(),
    sma_visible: [
      document.getElementById('cfg_sma50')?.checked ?? true,
      document.getElementById('cfg_sma200')?.checked ?? true,
    ],
    sma_spans: getConfiguredSmaSpans(),
    volume_visible: document.getElementById('cfg_volume')?.checked ?? false,
    rs_line_visible: document.getElementById('cfg_rs_line')?.checked ?? true,
    larsson_visible: document.getElementById('cfg_larsson')?.checked ?? true,
    larsson_span: parseInt(document.getElementById('cfg_larsson_span')?.value || '32', 10),
    ep_markers_visible: document.getElementById('cfg_ep_markers')?.checked ?? true,
    climax_markers_visible: document.getElementById('cfg_climax_markers')?.checked ?? true,
    pivot_low_markers_visible: document.getElementById('cfg_pivot_low_markers')?.checked ?? true,
    major_rev_markers_visible: document.getElementById('cfg_major_rev_markers')?.checked ?? true,
    hl_floor_markers_visible: document.getElementById('cfg_hl_floor_markers')?.checked ?? true,
    ll_ceiling_markers_visible: document.getElementById('cfg_ll_ceiling_markers')?.checked ?? true,
    pivot_intrabar_price_visible: document.getElementById('cfg_pivot_intrabar_price')?.checked ?? true,
    pivot_zoom_text_visible: document.getElementById('cfg_pivot_zoom_text')?.checked ?? true,
    auto_vol_thresh: document.getElementById('cfg_auto_vol_thresh')?.checked ?? false,
    climax_thresh: parseFloat(document.getElementById('cfg_climax_thresh')?.value || '50'),
    per_model_thresholds: { ...savedManualModelThresholds },
    pivot_model_ver: document.getElementById('cfg_pivot_model_ver')?.value || 'wickless',
    futures_model_mode: futuresModelMode || 'wickless',
    futures_pivot_email: document.getElementById('cfg_futures_pivot_email')?.checked ?? true,
    stock_pivot_email: document.getElementById('cfg_stock_pivot_email')?.checked ?? false,
    history_window: historyWindow || '2y',
  };

  try {
    localStorage.setItem('watchlist_chart_settings', JSON.stringify(settings));
  } catch (e) {}

  clearTimeout(_persistChartSettingsTimer);
  _persistChartSettingsTimer = setTimeout(() => {
    fetch('/api/chart_settings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(settings),
    }).catch(() => {});
  }, 250);
}

function onPivotModelVerChange() {
  const mvEl = document.getElementById('cfg_pivot_model_ver');
  const val = mvEl ? mvEl.value : 'v3';
  futuresModelMode = (val === 'wickless') ? 'wickless' : (val === 'trendlab' ? 'trendlab' : 'current');
  try {
    localStorage.setItem('ep_futures_model_mode', futuresModelMode);
    localStorage.setItem('ep_wl_pivot_model_ver', val);
  } catch (e) {}
  syncFuturesModelModeUI();
  const isWl = (val === 'wickless');
  fetch('/api/tws_live_poll', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      action: 'set',
      futures_model_mode: futuresModelMode,
      use_wickless: isWl,
    }),
  }).then(r => r.json()).then(data => {
    if (data) applyTwsLivePollPayload(data, true);
  }).catch(() => {});
  persistChartSettings();
  loadChart(false, true);
}

function getConfiguredEmaSpans() {
  return [0, 1, 2, 3].map(i => {
    const v = parseInt(document.getElementById(`cfg_ema_span_${i}`)?.value || '10', 10);
    return isNaN(v) ? 10 : Math.max(2, Math.min(500, v));
  });
}

function getConfiguredSmaSpans() {
  return [0, 1].map(i => {
    const v = parseInt(document.getElementById(`cfg_sma_span_${i}`)?.value || '50', 10);
    return isNaN(v) ? 50 : Math.max(2, Math.min(500, v));
  });
}

function onMaSpanChange() {
  persistChartSettings();
  loadChart(false);
}

// TWS Live Developing Daily Bar & Real-Time ML Pivot Alert State
let twsLiveState = {
  enabled: false,
  status: {},
  developing_bars: {},
  pivot_scores: {},
  alerts: [],
  seenAlertIds: new Set(),
  audioEnabled: true,
  alertsHidden: false,
  pollTimer: null,
  lastViewedBarSig: '',
  isInitialSync: true,
};

window.addEventListener('DOMContentLoaded', async () => {
  try {
    twsLiveState.alertsHidden = localStorage.getItem('ep_wl_hide_tws_alerts') === '1';
  } catch (e) {}
  restoreSavedChartSettings();
  initChartEngine();

  // 1. Immediately load watchlists so left pane and group selector populate instantaneously
  try {
    await loadWatchlists();
  } catch (e) {
    console.error('Failed to load watchlists:', e);
  }

  // 2. Immediately load active chart without waiting for universe catalog
  try {
    loadChart();
  } catch (e) {
    console.error('Failed to load initial chart:', e);
  }

  // 3. Load catalog and sync TWS poll status asynchronously in parallel without blocking chart
  loadCatalog().catch(e => console.error('Failed to load catalog:', e));
  syncTwsLivePollStatus().catch(e => console.error('Failed to sync TWS live poll status:', e));
});

function toggleHideTwsAlerts(forceHide) {
  if (typeof forceHide === 'boolean') {
    twsLiveState.alertsHidden = forceHide;
    if (forceHide && leftTab === 'alerts') {
      switchLeftTab('watchlists');
    } else if (!forceHide && leftTab !== 'alerts') {
      switchLeftTab('alerts');
    }
  } else {
    if (leftTab === 'alerts') {
      switchLeftTab('watchlists');
    } else {
      switchLeftTab('alerts');
    }
  }
  renderTwsAlertBanner();
}

function playPivotAlertSound(isMajor = false) {
  if (!twsLiveState.audioEnabled || twsLiveState.alertsHidden) return;
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    const ctx = new AudioCtx();
    const freqs = isMajor ? [659.25, 880.0, 1174.66] : [587.33, 880.0];
    freqs.forEach((f, idx) => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = 'sine';
      osc.frequency.setValueAtTime(f, ctx.currentTime + idx * 0.13);
      gain.gain.setValueAtTime(0.14, ctx.currentTime + idx * 0.13);
      gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + idx * 0.13 + 0.25);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(ctx.currentTime + idx * 0.13);
      osc.stop(ctx.currentTime + idx * 0.13 + 0.26);
    });
  } catch (e) {}
}

let _wicklessAudioCtx = null;
let _testWicklessDirToggle = false;
let _seenWicklessDetections = new Set();
let _clientRecordedWicklessKeys = new Set();

function getWicklessAudioContext() {
  try {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    if (!_wicklessAudioCtx) {
      _wicklessAudioCtx = new AudioCtx();
    }
    if (_wicklessAudioCtx.state === 'suspended') {
      _wicklessAudioCtx.resume().catch(() => {});
    }
    return _wicklessAudioCtx;
  } catch (e) {
    return null;
  }
}

function playSpecialWicklessSound(direction = 'LONG') {
  if (!twsLiveState.audioEnabled || twsLiveState.alertsHidden) return;
  try {
    const ctx = getWicklessAudioContext();
    if (!ctx) return;

    const isLong = String(direction || '').toUpperCase().includes('LONG') || String(direction || '').toLowerCase().includes('low');

    // Distinct institutional audio profiles:
    // LONG / Low Pivot (support bounce): Ascending chime arpeggio [523.25, 659.25, 783.99, 1046.50] (C5 -> E5 -> G5 -> C6)
    // SHORT / High Pivot (resistance rejection): Descending cascade [1046.50, 880.00, 698.46, 523.25] (C6 -> A5 -> F5 -> C5)
    const notes = isLong
      ? [
          { f: 523.25, t: 0.00, d: 0.22, type: 'triangle', g: 0.16 },
          { f: 659.25, t: 0.09, d: 0.24, type: 'sine', g: 0.18 },
          { f: 783.99, t: 0.18, d: 0.28, type: 'sine', g: 0.20 },
          { f: 1046.50, t: 0.27, d: 0.45, type: 'triangle', g: 0.22 },
        ]
      : [
          { f: 1046.50, t: 0.00, d: 0.22, type: 'triangle', g: 0.22 },
          { f: 880.00, t: 0.09, d: 0.24, type: 'sine', g: 0.20 },
          { f: 698.46, t: 0.18, d: 0.26, type: 'sine', g: 0.18 },
          { f: 523.25, t: 0.27, d: 0.45, type: 'triangle', g: 0.16 },
        ];

    const baseT = ctx.currentTime;
    notes.forEach(n => {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = n.type;
      osc.frequency.setValueAtTime(n.f, baseT + n.t);

      gain.gain.setValueAtTime(0.001, baseT + n.t);
      gain.gain.linearRampToValueAtTime(n.g, baseT + n.t + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, baseT + n.t + n.d);

      osc.connect(gain);
      gain.connect(ctx.destination);

      osc.start(baseT + n.t);
      osc.stop(baseT + n.t + n.d + 0.02);
    });
  } catch (e) {
    console.warn('Wickless audio playback error:', e);
  }
}

function testSpecialWicklessSound() {
  _testWicklessDirToggle = !_testWicklessDirToggle;
  const testDir = _testWicklessDirToggle ? 'LONG' : 'SHORT';
  playSpecialWicklessSound(testDir);
  showWicklessToastNotification('NQ=F', '15m', {
    pivot_type: testDir === 'SHORT' ? 'WL High' : 'WL Low',
    earliest_price: testDir === 'SHORT' ? 21425.50 : 21310.25,
    earliest_time: new Date().toLocaleTimeString('en-US', { hour12: false, timeZone: 'America/New_York' }) + ' ET',
    prob_pct: testDir === 'SHORT' ? 74.2 : 68.9,
    mfe_pts: testDir === 'SHORT' ? 52.5 : 48.0,
    mae_pts: testDir === 'SHORT' ? 14.5 : 12.0,
    is_test: true,
  }, testDir);
}

function showWicklessToastNotification(symbol, interval, ev, dir) {
  const container = document.getElementById('wickless_toast_container');
  if (!container) return;

  const isLong = String(dir || '').toUpperCase().includes('LONG') || String(dir || '').toLowerCase().includes('low');
  const pivName = ev.pivot_type || (isLong ? 'WL Low' : 'WL High');
  const detLvl = ev.exact_detection_level || ev.earliest_price || ev.trigger_price || ev.extreme_price || 0.0;
  const prob = (Number(ev.prob_pct) || 0).toFixed(1);
  const touchTime = ev.touch_time_et || ev.earliest_time || '';
  const accentColor = isLong ? '#10b981' : '#f43f5e';
  const badgeBg = isLong ? 'rgba(16,185,129,0.18)' : 'rgba(244,63,94,0.18)';
  const borderCol = isLong ? 'rgba(16,185,129,0.5)' : 'rgba(244,63,94,0.5)';
  const localTimeStr = new Date().toLocaleTimeString();

  const toast = document.createElement('div');
  toast.className = 'wickless-toast';
  toast.style.cssText = `
    background: #0f172a;
    border: 1px solid ${borderCol};
    box-shadow: 0 10px 25px -5px rgba(0,0,0,0.6), 0 0 16px ${isLong ? 'rgba(16,185,129,0.25)' : 'rgba(244,63,94,0.25)'};
    border-radius: 8px;
    padding: 10px 14px;
    color: #f8fafc;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
    display: flex;
    flex-direction: column;
    gap: 4px;
    pointer-events: auto;
    cursor: pointer;
    transition: opacity 0.3s ease, transform 0.3s ease;
  `;

  toast.innerHTML = `
    <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
      <div style="display:flex; align-items:center; gap:6px;">
        <span style="font-size:14px; color:#fbbf24;">⚡</span>
        <span style="font-weight:800; font-size:13px; color:#f8fafc;">${symbol} <span style="font-size:11px; color:#94a3b8;">${interval.toUpperCase()}</span></span>
        <span style="font-size:10px; font-weight:700; padding:2px 6px; border-radius:4px; background:${badgeBg}; color:${accentColor}; border:1px solid ${borderCol};">
          ${pivName} (${dir})
        </span>
      </div>
      <div style="font-size:10px; color:#94a3b8;">${localTimeStr}</div>
    </div>
    <div style="display:flex; align-items:baseline; justify-content:space-between; gap:10px; margin-top:2px;">
      <div>
        <span style="font-size:11px; color:#94a3b8;">Detection Level:</span>
        <span style="font-size:14px; font-weight:800; color:#38bdf8; font-family:monospace; margin-left:4px;">$${Number(detLvl).toFixed(2)}</span>
      </div>
      <div style="font-size:11px;">
        <span style="color:#94a3b8;">Prob:</span>
        <span style="font-weight:800; color:${accentColor};">${prob}%</span>
      </div>
    </div>
    ${touchTime ? `<div style="font-size:10px; color:#64748b;">Exact Touch: ${touchTime} • Documented to CSV</div>` : `<div style="font-size:10px; color:#64748b;">Documented to CSV &amp; Log file</div>`}
  `;

  toast.onclick = () => {
    openWicklessLogModal();
  };

  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateY(10px)';
    setTimeout(() => {
      toast.remove();
    }, 350);
  }, 6500);
}

async function recordFuturesWicklessDetection(payload) {
  if (!payload || !payload.symbol) return;
  const dedupKey = `${payload.symbol}_${payload.interval}_${payload.bar_time}_${payload.direction}_${payload.exact_detection_level}`;
  if (_clientRecordedWicklessKeys.has(dedupKey)) {
    return;
  }
  _clientRecordedWicklessKeys.add(dedupKey);

  try {
    const res = await fetch('/api/record_futures_wickless_detection', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    return await res.json();
  } catch (e) {
    console.error('Failed to document wickless detection:', e);
  }
}

function openWicklessLogModal() {
  const modal = document.getElementById('wickless_log_modal');
  if (modal) modal.style.display = 'flex';
  loadWicklessLogData();
}

function closeWicklessLogModal() {
  const modal = document.getElementById('wickless_log_modal');
  if (modal) modal.style.display = 'none';
}

async function loadWicklessLogData() {
  const container = document.getElementById('wl_log_table_container');
  const summary = document.getElementById('wl_log_summary_text');
  if (!container) return;

  if (summary) summary.textContent = 'Loading documented wickless detections from CSV...';
  try {
    const res = await fetch('/api/futures_wickless_detections?limit=100');
    const data = await res.json();
    const rows = data.detections || [];
    const count = data.total_count || rows.length;

    if (summary) {
      summary.innerHTML = `Showing <b>${rows.length}</b> most recent of <b>${count}</b> total documented detections (<code style="color:#fbbf24;">${data.file_csv || 'data/futures_wickless_pivot_detections.csv'}</code>)`;
    }

    if (!rows.length) {
      container.innerHTML = `
        <div style="padding:40px 20px; text-align:center; color:#64748b; font-size:12px;">
          <div style="font-size:28px; margin-bottom:8px;">⚡</div>
          No real-time wickless pivot detections documented yet.<br>
          When a real-time wickless pivot is detected on an intraday futures chart, it will automatically play a special sound and record the exact timestamp and detection level here.
        </div>
      `;
      return;
    }

    let html = `
      <table style="width:100%; border-collapse:collapse; font-size:11px; text-align:left;">
        <thead>
          <tr style="border-bottom:1px solid #1e293b; background:#0f172a; color:#94a3b8; font-size:10px; text-transform:uppercase;">
            <th style="padding:8px 10px;">Detection Time (Local / ET)</th>
            <th style="padding:8px 10px;">Symbol</th>
            <th style="padding:8px 10px;">TF</th>
            <th style="padding:8px 10px;">Type / Dir</th>
            <th style="padding:8px 10px; text-align:right;">Exact Detection Level</th>
            <th style="padding:8px 10px; text-align:right;">Prob (≥ Thr)</th>
            <th style="padding:8px 10px;">Bar Time / Touch</th>
            <th style="padding:8px 10px; text-align:right;">MFE / MAE</th>
            <th style="padding:8px 10px;">Source</th>
          </tr>
        </thead>
        <tbody>
    `;

    rows.forEach((r, idx) => {
      const isLong = String(r.direction || '').toUpperCase() === 'LONG';
      const dirCol = isLong ? '#10b981' : '#f43f5e';
      const dirBg = isLong ? 'rgba(16,185,129,0.12)' : 'rgba(244,63,94,0.12)';
      const bg = idx % 2 === 0 ? 'transparent' : 'rgba(15,23,42,0.4)';
      const detLvl = parseFloat(r.exact_detection_level || 0);
      const mfe = r.mfe_pts ? `<span style="color:#10b981;">+${r.mfe_pts}</span>` : '-';
      const mae = r.mae_pts ? `<span style="color:#f43f5e;">${r.mae_pts}</span>` : '-';

      html += `
        <tr style="border-bottom:1px solid #1e293b; background:${bg};">
          <td style="padding:8px 10px; font-family:monospace; color:#cbd5e1;">
            <div>${r.detection_time_local || '-'}</div>
            <div style="font-size:9px; color:#64748b;">${r.detection_time_et || ''}</div>
          </td>
          <td style="padding:8px 10px; font-weight:800; color:#f8fafc;">${r.symbol || '-'}</td>
          <td style="padding:8px 10px;"><span style="background:#1e293b; padding:2px 5px; border-radius:3px; font-size:10px;">${(r.interval || '').toUpperCase()}</span></td>
          <td style="padding:8px 10px;">
            <span style="color:${dirCol}; background:${dirBg}; padding:2px 6px; border-radius:4px; font-weight:700; font-size:10px;">
              ${r.pivot_type || (isLong ? 'WL Low' : 'WL High')} (${r.direction || (isLong ? 'LONG' : 'SHORT')})
            </span>
          </td>
          <td style="padding:8px 10px; text-align:right; font-family:monospace; font-weight:700; color:#38bdf8; font-size:12px;">
            $${isNaN(detLvl) ? r.exact_detection_level : detLvl.toFixed(2)}
          </td>
          <td style="padding:8px 10px; text-align:right;">
            <span style="color:${dirCol}; font-weight:700;">${r.prob_pct || '-'}%</span>
            <span style="color:#64748b; font-size:9px;">(≥ ${r.threshold_pct || 50}%)</span>
          </td>
          <td style="padding:8px 10px; color:#94a3b8; font-size:10px;">
            <div>${r.bar_time || '-'}</div>
            ${r.touch_time_et ? `<div style="color:#64748b; font-size:9px;">Touch: ${r.touch_time_et}</div>` : ''}
          </td>
          <td style="padding:8px 10px; text-align:right; font-family:monospace; font-size:10px;">
            ${mfe} / ${mae}
          </td>
          <td style="padding:8px 10px; color:#64748b; font-size:10px;">${r.source || 'Realtime'}</td>
        </tr>
      `;
    });

    html += `</tbody></table>`;
    container.innerHTML = html;
  } catch (e) {
    if (summary) summary.textContent = 'Error loading wickless detection log.';
    container.innerHTML = `<div style="padding:20px; color:#f43f5e;">Failed to load wickless detections: ${e.message}</div>`;
  }
}

function checkRealtimeWicklessChartDetection(data) {
  if (!data || !data.is_intraday || isRatioMode || !isNqSymbol(partA)) return;
  if (futuresModelMode !== 'wickless') return;
  if (twsLiveState.isInitialSync) return;

  const bars = data.bars || [];
  if (!bars.length) return;
  const lastBar = bars[bars.length - 1];
  const lastBarTime = String(lastBar.time);

  const devBar = (twsLiveState.developing_bars || {})[partA];
  if (devBar && devBar.stale) return;
  const stepSec = chartInterval === '5m' ? 300 : (chartInterval === '15m' ? 900 : (chartInterval === '1h' ? 3600 : 14400));
  const nowUnix = Math.floor(Date.now() / 1000);
  const isRecent = (devBar && !devBar.stale && devBar.source !== 'Datastore-EOD') || (Number(lastBar.time) > 0 && (nowUnix - Number(lastBar.time)) <= stepSec * 3);

  if (!isRecent) return;

  const exh = data.exhaustion || {};
  const thrMap = getEffectivePivotThresholds(exh, data.performance || {});

  const candidateLists = [
    { events: exh.ut_high_events || exh.climax_events || [], thr: thrMap.ut_high ?? 55, dir: 'SHORT', type: 'WL High' },
    { events: exh.dt_high_events || [], thr: thrMap.dt_high ?? 55, dir: 'SHORT', type: 'WL High' },
    { events: exh.ut_low_events || [], thr: thrMap.ut_low ?? 45, dir: 'LONG', type: 'WL Low' },
    { events: exh.dt_low_events || [], thr: thrMap.dt_low ?? 50, dir: 'LONG', type: 'WL Low' },
  ];

  candidateLists.forEach(grp => {
    (grp.events || []).forEach(ev => {
      if (!ev.is_wickless) return;
      if (String(ev.date) !== lastBarTime) return;
      if (ev.prob_pct < grp.thr) return;

      const detLvl = ev.exact_detection_level || ev.earliest_price || ev.trigger_price || ev.extreme_price || (grp.dir === 'SHORT' ? lastBar.high : lastBar.low);
      const dedupKey = `chart_${partA}_${chartInterval}_${lastBarTime}_${grp.dir}_${Number(detLvl).toFixed(2)}`;

      if (_seenWicklessDetections.has(dedupKey)) return;
      _seenWicklessDetections.add(dedupKey);

      playSpecialWicklessSound(grp.dir);

      showWicklessToastNotification(partA, chartInterval, {
        ...ev,
        pivot_type: grp.type,
        exact_detection_level: detLvl,
      }, grp.dir);

      recordFuturesWicklessDetection({
        symbol: partA,
        interval: chartInterval,
        pivot_type: grp.type,
        direction: grp.dir,
        exact_detection_level: detLvl,
        touch_time_et: ev.earliest_time || '',
        bar_time: lastBarTime,
        prob_pct: ev.prob_pct,
        threshold_pct: grp.thr,
        current_price: lastBar.close,
        mfe_pts: ev.mfe_pts,
        mae_pts: ev.mae_pts,
        source: 'Realtime Intraday Chart Detection'
      });
    });
  });
}

function toggleTwsAlertAudio() {
  twsLiveState.audioEnabled = !twsLiveState.audioEnabled;
  const btn = document.getElementById('btn_tws_alert_audio');
  if (btn) {
    btn.textContent = twsLiveState.audioEnabled ? '🔊 Audio ON' : '🔇 Muted';
  }
}

async function clearTwsPivotAlerts() {
  try {
    const res = await fetch('/api/tws_live_poll', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ action: 'clear_alerts' }),
    });
    const data = await res.json();
    applyTwsLivePollPayload(data, false);
  } catch (e) {
    const bar = document.getElementById('tws_pivot_alert_bar');
    if (bar) bar.style.display = 'none';
  }
}

function updateTwsPollStatusUI() {
  const chk = document.getElementById('cfg_tws_live_poll');
  if (chk) chk.checked = !!twsLiveState.enabled;

  const badge = document.getElementById('tws_poll_status_badge');
  if (!badge) return;
  const st = twsLiveState.status || {};
  if (!twsLiveState.enabled) {
    badge.textContent = 'OFF';
    badge.style.background = '#162032';
    badge.style.color = '#94a3b8';
    badge.style.borderColor = '#26354d';
    badge.title = 'TWS Developing Daily Bar Polling is OFF';
    updateHeaderDevelopingBarBadge();
    return;
  }

  const src = st.source || 'polling';
  const iv = st.poll_interval_sec ? `${Math.round(st.poll_interval_sec)}s` : '12s';
  const nSyms = st.symbols_polled || Object.keys(twsLiveState.developing_bars || {}).length || 0;
  if (st.tws_connected) {
    badge.textContent = `🟢 TWS:${st.tws_port || 7497} (${nSyms} · ${iv})`;
    badge.style.background = 'rgba(16,185,129,0.16)';
    badge.style.color = '#34d399';
    badge.style.borderColor = 'rgba(16,185,129,0.45)';
  } else if (src.includes('yfinance')) {
    badge.textContent = `🟡 YF-Fallback (${nSyms} · ${iv})`;
    badge.style.background = 'rgba(245,158,11,0.16)';
    badge.style.color = '#fbbf24';
    badge.style.borderColor = 'rgba(245,158,11,0.45)';
  } else if (st.consecutive_failures > 0) {
    badge.textContent = `🟠 Retry (${iv})`;
    badge.style.background = 'rgba(249,115,22,0.18)';
    badge.style.color = '#fb923c';
    badge.style.borderColor = 'rgba(249,115,22,0.45)';
  } else {
    badge.textContent = `🔵 LIVE (${nSyms} · ${iv})`;
    badge.style.background = 'rgba(56,189,248,0.16)';
    badge.style.color = '#38bdf8';
    badge.style.borderColor = 'rgba(56,189,248,0.45)';
  }
  badge.title = `Source: ${src} | Watchlist: ${st.watchlist_name || 'Portfolio'} (${nSyms} syms) | Interval: ${iv} | Last Poll: ${st.last_poll_iso || '--'}${st.last_error ? ' | Note: ' + st.last_error : ''}`;
  updateHeaderDevelopingBarBadge();
}

function updateHeaderDevelopingBarBadge() {
  const hdrBadge = document.getElementById('hdr_dev_bar_badge');
  if (!hdrBadge) return;
  if (!twsLiveState.enabled || isRatioMode) {
    hdrBadge.style.display = 'none';
    return;
  }
  const devBar = (twsLiveState.developing_bars || {})[partA];
  if (!devBar) {
    hdrBadge.style.display = 'none';
    return;
  }
  if (currentChartData && currentChartData.is_intraday && Array.isArray(currentChartData.bars) && currentChartData.bars.length) {
    const lastB = currentChartData.bars[currentChartData.bars.length - 1];
    const barChg = lastB.open > 0 ? ((lastB.close / lastB.open - 1) * 100) : 0;
    const bSign = barChg >= 0 ? '+' : '';
    hdrBadge.style.display = 'inline-block';
    hdrBadge.textContent = `📡 ${String(chartInterval).toUpperCase()} BAR $${Number(lastB.close).toFixed(2)} (${bSign}${barChg.toFixed(2)}% · H:${Number(lastB.high).toFixed(2)} L:${Number(lastB.low).toFixed(2)})`;
    return;
  }
  const ret = Number(devBar.ret_1d_pct || 0);
  const sign = ret >= 0 ? '+' : '';
  hdrBadge.style.display = 'inline-block';
  hdrBadge.textContent = `📡 DEV BAR $${Number(devBar.close).toFixed(2)} (${sign}${ret.toFixed(1)}% · H:${Number(devBar.high).toFixed(2)} L:${Number(devBar.low).toFixed(2)})`;
}

let centerView = 'chart';

function switchCenterView(view) {
  centerView = view;
  const btnChart = document.getElementById('cview_btn_chart');
  const btnAlerts = document.getElementById('cview_btn_alerts');
  if (btnChart) btnChart.classList.toggle('active', view === 'chart');
  if (btnAlerts) btnAlerts.classList.toggle('active', view === 'alerts');

  const chartArea = document.getElementById('chart_view_container');
  const alertsArea = document.getElementById('center_alerts_view');
  if (chartArea) chartArea.style.display = view === 'chart' ? 'flex' : 'none';
  if (alertsArea) alertsArea.style.display = view === 'alerts' ? 'flex' : 'none';

  if (view === 'chart') {
    if (chart) {
      setTimeout(() => {
        const c = document.getElementById('chart_tv');
        if (c && c.parentElement) {
          chart.applyOptions({ width: c.parentElement.clientWidth, height: c.parentElement.clientHeight });
        }
        scheduleLarssonRender();
        renderAllDrawings();
      }, 50);
    }
  } else if (view === 'alerts') {
    renderCenterAlertsView();
  }
}

function loadAlertItem(symbol, tf, modelMode, probPct) {
  if (centerView !== 'chart') switchCenterView('chart');
  if (modelMode && ['wickless', 'current'].includes(modelMode)) {
    setFuturesModelMode(modelMode);
  }
  if (probPct && !isNaN(probPct)) {
    const curThr = getEffectivePivotThresholds().ut_high || 50;
    if (probPct < curThr) {
      const pRounded = Math.floor(probPct);
      ['cfg_thr_ut_high', 'cfg_thr_dt_high', 'cfg_thr_ut_low', 'cfg_thr_dt_low'].forEach(id => {
        const el = document.getElementById(id);
        if (el && parseFloat(el.value) > pRounded) el.value = pRounded;
      });
      const allEl = document.getElementById('cfg_climax_thresh');
      if (allEl && parseFloat(allEl.value) > pRounded) allEl.value = pRounded;
    }
  }
  if (tf && ['5m', '15m', '1h', '4h'].includes(String(tf).toLowerCase())) {
    partA = symbol;
    isRatioMode = false;
    partB = '';
    selectedNqCardTf = String(tf).toLowerCase();
    syncRatioHeaderUI();
    setChartInterval(selectedNqCardTf);
  } else {
    selectChartIdentifier(symbol);
  }
}

function renderTwsAlertBanner() {
  const alerts = twsLiveState.alerts || [];
  const cnt = alerts.length;

  // Keep compatibility elements in DOM for tests while keeping above-chart area completely clean
  const bar = document.getElementById('tws_pivot_alert_bar');
  if (bar) bar.style.display = 'none';

  const toggleBtn = document.getElementById('btn_toggle_tws_alerts');
  if (toggleBtn) {
    if (twsLiveState.alertsHidden) {
      toggleBtn.textContent = cnt > 0 ? `🔕 ${cnt}` : '🔕';
      toggleBtn.style.color = cnt > 0 ? '#fbbf24' : '#64748b';
      toggleBtn.title = `Alerts Hidden (${cnt} active alerts) — Click to open Alerts tab`;
    } else {
      toggleBtn.textContent = cnt > 0 ? `🔔 ${cnt}` : '🔔';
      toggleBtn.style.color = cnt > 0 ? '#fbbf24' : '#cbd5e1';
      toggleBtn.title = `${cnt} Active ML Pivot Alerts — Click to open Alerts tab`;
    }
  }

  const tabBadge = document.getElementById('ltab_alerts_badge');
  if (tabBadge) {
    tabBadge.textContent = cnt;
    tabBadge.style.display = cnt > 0 ? 'inline-block' : 'none';
  }

  const centerBadge = document.getElementById('cview_alerts_badge');
  if (centerBadge) {
    centerBadge.textContent = cnt;
    centerBadge.style.display = cnt > 0 ? 'inline-block' : 'none';
  }

  renderTwsAlertTab();
  if (centerView === 'alerts') {
    renderCenterAlertsView();
  }
}

function renderTwsAlertTab() {
  const container = document.getElementById('alerts_items_container');
  const countBadge = document.getElementById('alerts_header_count');
  const tabBadge = document.getElementById('ltab_alerts_badge');
  const centerBadge = document.getElementById('cview_alerts_badge');
  const bellBtn = document.getElementById('btn_toggle_tws_alerts');
  const audioBtn = document.getElementById('btn_alerts_tab_audio');
  const filterType = (document.getElementById('alerts_filter_select')?.value || 'all').toLowerCase();
  const searchQ = (document.getElementById('alerts_search_input')?.value || '').trim().toLowerCase();

  const alerts = twsLiveState.alerts || [];
  const cnt = alerts.length;

  if (countBadge) countBadge.textContent = cnt;
  if (tabBadge) {
    tabBadge.textContent = cnt;
    tabBadge.style.display = cnt > 0 ? 'inline-block' : 'none';
  }
  if (centerBadge) {
    centerBadge.textContent = cnt;
    centerBadge.style.display = cnt > 0 ? 'inline-block' : 'none';
  }
  if (bellBtn) {
    bellBtn.textContent = cnt > 0 ? `🔔 ${cnt}` : '🔔';
    bellBtn.style.color = cnt > 0 ? '#fbbf24' : '#64748b';
    bellBtn.title = `${cnt} Active ML Pivot Alerts — Click to open Alerts tab`;
  }
  if (audioBtn) {
    audioBtn.textContent = twsLiveState.audioEnabled ? '🔊 Audio ON' : '🔇 Muted';
    audioBtn.style.color = twsLiveState.audioEnabled ? '#34d399' : '#94a3b8';
  }

  if (!container) return;

  const filtered = alerts.filter(a => {
    if (!a) return false;
    const sym = String(a.symbol || '').toLowerCase();
    const lbl = String(a.pivot_label || '').toLowerCase();
    const msg = String(a.message || '').toLowerCase();
    if (searchQ && !sym.includes(searchQ) && !lbl.includes(searchQ) && !msg.includes(searchQ)) {
      return false;
    }
    const isFut = !!(a.timeframe || ['NQ=F', 'MNQ=F', 'GC=F', 'MGC=F', 'CL=F', 'MCL=F', 'BTC=F', 'MBT=F'].includes(String(a.symbol || '').toUpperCase()));
    if (filterType === 'futures' && !isFut) return false;
    if (filterType === 'stocks' && isFut) return false;
    if (filterType === 'high' && !a.is_high_pivot) return false;
    if (filterType === 'low' && a.is_high_pivot) return false;
    return true;
  });

  if (!filtered.length) {
    container.innerHTML = `
      <div style="text-align:center; padding:30px 10px; color:#64748b; font-size:12px;">
        <div style="font-size:24px; margin-bottom:8px;">🎯</div>
        ${alerts.length ? 'No alerts match current search filter.' : 'No active ML pivot alerts at this time.'}<br>
        <span style="font-size:10px; color:#475569;">Polling TWS developing bars for real-time pivot triggers...</span>
      </div>`;
    return;
  }

  container.innerHTML = '';
  filtered.forEach(a => {
    const card = document.createElement('div');
    const isHi = a.is_high_pivot;
    const isMaj = a.pivot_type === 'maj_ut_top' || a.pivot_type === 'maj_dt_low';
    const isHighProb = Number(a.prob_pct) >= 55;
    const borderColor = isHighProb ? (isHi ? '#f43f5e' : '#10b981') : (isMaj ? '#fbbf24' : (isHi ? '#fb923c' : '#38bdf8'));
    const bg = isHighProb
      ? (isHi ? 'rgba(244,63,94,0.12)' : 'rgba(16,185,129,0.12)')
      : (isMaj ? 'rgba(251,191,36,0.10)' : (isHi ? 'rgba(251,146,60,0.10)' : 'rgba(56,189,248,0.10)'));

    card.className = 'wl-item';
    card.style.flexDirection = 'column';
    card.style.alignItems = 'stretch';
    card.style.padding = '8px 10px';
    card.style.gap = '5px';
    card.style.borderLeft = `3px solid ${borderColor}`;
    card.style.background = bg;
    card.style.borderRadius = '5px';
    card.style.cursor = 'pointer';
    card.style.transition = 'all 0.15s ease';

    const tp = a.trade_plan || a;
    const rawBarTime = (tp.bar_time || a.bar_time || a.time_et || a.date || '').replace(/^\d{4}-/, '');
    const detSfx = (a.time_et && !rawBarTime.includes(a.time_et)) ? ` (${a.time_et})` : '';
    const timeTag = rawBarTime ? `${rawBarTime}${detSfx}` : '';
    const detPrice = tp.trigger_price || tp.entry_px || tp.entry_price || a.trigger_price;
    const trigSfx = detPrice ? ` · Trig $${Number(detPrice).toFixed(2)}` : '';
    const tfBadge = a.timeframe ? String(a.timeframe).toUpperCase() : '1D';
    const isWl = !!(a.is_wickless || a.model_mode === 'wickless');
    const isFut = !!(a.timeframe || isNqSymbol(a.symbol));
    const wlBadge = isFut
      ? (isWl
          ? `<span style="font-size:9px; font-weight:800; padding:1px 4px; border-radius:3px; background:rgba(245,158,11,0.22); color:#fbbf24; border:1px solid rgba(245,158,11,0.45);" title="Wickless Model (Intrabar Touch — 0 Wick Lag)">⚡ WICKLESS</span>`
          : `<span style="font-size:9px; font-weight:800; padding:1px 4px; border-radius:3px; background:rgba(100,116,139,0.22); color:#94a3b8; border:1px solid rgba(100,116,139,0.45);" title="Current Model (Rejection Wick at Close)">CURRENT</span>`)
      : '';

    card.innerHTML = `
      <div style="display:flex; align-items:center; justify-content:space-between;">
        <div style="display:flex; align-items:center; gap:6px;">
          <span style="font-weight:900; font-size:13px; color:#fff;">${a.symbol}</span>
          <span style="font-size:9px; font-weight:800; padding:1px 5px; border-radius:3px; background:#1e293b; color:#38bdf8; border:1px solid rgba(56,189,248,0.3);">${tfBadge}</span>
          ${wlBadge}
          <span style="font-size:10px; color:#94a3b8;">${timeTag}</span>
        </div>
        <span style="font-size:11px; font-weight:800; color:${borderColor};">${a.pivot_label} ${Number(a.prob_pct).toFixed(0)}%</span>
      </div>
      <div style="display:flex; align-items:center; justify-content:space-between; font-size:11px;">
        <span style="color:#cbd5e1;">Price: <b style="color:#fff;">$${Number(a.bar_price).toFixed(2)}</b>${trigSfx}</span>
        ${tp.pred_ratio ? `<span style="color:#38bdf8; font-weight:800;">Ratio ${Number(tp.pred_ratio).toFixed(1)}x</span>` : ''}
      </div>
      ${(tp.pred_mfe_pts !== undefined || a.extreme_price !== undefined || detPrice) ? `
      <div style="display:flex; gap:6px; font-size:10px; background:#080c14; padding:4px 6px; border-radius:4px; border:1px solid #1e293b; color:#94a3b8; justify-content:space-between;">
        ${detPrice ? `<span>Trigger: <b style="color:#38bdf8;">$${Number(detPrice).toFixed(1)}</b></span>` : ''}
        ${(tp.extreme_price || a.extreme_price) ? `<span>Extreme: <b style="color:#fbbf24;">$${Number(tp.extreme_price || a.extreme_price).toFixed(1)}</b></span>` : ''}
        ${tp.pred_mfe_pts ? `<span>MFE: <b style="color:#34d399;">+${Number(tp.pred_mfe_pts).toFixed(1)}pt</b></span>` : ''}
        ${tp.pred_mae_pts ? `<span>MAE: <b style="color:#f87171;">-${Number(tp.pred_mae_pts).toFixed(1)}pt</b></span>` : ''}
      </div>` : ''}
    `;

    card.title = `${a.message} — Click to view ${a.symbol} [${tfBadge}] chart and ML pivot signals`;
    card.onclick = () => loadAlertItem(a.symbol, a.timeframe, isWl ? 'wickless' : 'current', a.prob_pct);

    container.appendChild(card);
  });
}

function renderCenterAlertsView() {
  const alerts = twsLiveState.alerts || [];
  const tableWrap = document.getElementById('center_alerts_table_wrap');
  const totBadge = document.getElementById('center_alerts_total_badge');
  const futBadge = document.getElementById('center_alerts_fut_badge');
  const eqBadge = document.getElementById('center_alerts_eq_badge');
  const hiBadge = document.getElementById('center_alerts_hi_badge');
  const loBadge = document.getElementById('center_alerts_lo_badge');
  const audioBtn = document.getElementById('btn_center_alert_audio');
  const filterType = (document.getElementById('center_alerts_filter')?.value || 'all').toLowerCase();
  const searchQ = (document.getElementById('center_alerts_search')?.value || '').trim().toLowerCase();

  let nFut = 0, nEq = 0, nHi = 0, nLo = 0;
  alerts.forEach(a => {
    const isFut = !!(a.timeframe || ['NQ=F', 'MNQ=F', 'GC=F', 'MGC=F', 'CL=F', 'MCL=F', 'BTC=F', 'MBT=F'].includes(String(a.symbol || '').toUpperCase()));
    if (isFut) nFut++; else nEq++;
    if (a.is_high_pivot) nHi++; else nLo++;
  });

  if (totBadge) totBadge.textContent = `${alerts.length} Active`;
  if (futBadge) futBadge.textContent = `${nFut} Futures`;
  if (eqBadge) eqBadge.textContent = `${nEq} Equities`;
  if (hiBadge) hiBadge.textContent = `${nHi} Highs`;
  if (loBadge) loBadge.textContent = `${nLo} Lows`;
  if (audioBtn) {
    audioBtn.textContent = twsLiveState.audioEnabled ? '🔊 Audio ON' : '🔇 Muted';
    audioBtn.style.color = twsLiveState.audioEnabled ? '#34d399' : '#94a3b8';
  }

  if (!tableWrap) return;

  const filtered = alerts.filter(a => {
    if (!a) return false;
    const sym = String(a.symbol || '').toLowerCase();
    const lbl = String(a.pivot_label || '').toLowerCase();
    const msg = String(a.message || '').toLowerCase();
    if (searchQ && !sym.includes(searchQ) && !lbl.includes(searchQ) && !msg.includes(searchQ)) return false;
    const isFut = !!(a.timeframe || ['NQ=F', 'MNQ=F', 'GC=F', 'MGC=F', 'CL=F', 'MCL=F', 'BTC=F', 'MBT=F'].includes(String(a.symbol || '').toUpperCase()));
    if (filterType === 'futures' && !isFut) return false;
    if (filterType === 'stocks' && isFut) return false;
    if (filterType === 'high' && !a.is_high_pivot) return false;
    if (filterType === 'low' && a.is_high_pivot) return false;
    return true;
  });

  if (!filtered.length) {
    tableWrap.innerHTML = `
      <div style="text-align:center; padding:48px 16px; color:#64748b;">
        <div style="font-size:32px; margin-bottom:10px;">🎯</div>
        <div style="font-size:14px; font-weight:700; color:#94a3b8;">${alerts.length ? 'No alerts match current search filter.' : 'No active ML pivot alerts at this time.'}</div>
        <div style="font-size:11px; color:#475569; margin-top:4px;">When new real-time pivot high/lows are detected by the ML models, they will appear here.</div>
      </div>`;
    return;
  }

  let html = `
    <table style="width:100%; border-collapse:collapse; font-size:12px; text-align:left;">
      <thead>
        <tr style="background:#0e1726; color:#94a3b8; border-bottom:1px solid #1e293b; font-size:11px; text-transform:uppercase; letter-spacing:0.5px;">
          <th style="padding:10px 12px;">Time (ET)</th>
          <th style="padding:10px 12px;">Symbol</th>
          <th style="padding:10px 12px;">TF</th>
          <th style="padding:10px 12px;">Pivot Signal</th>
          <th style="padding:10px 12px;">Conviction</th>
          <th style="padding:10px 12px;">Current Price</th>
          <th style="padding:10px 12px;">Trigger & Telemetry</th>
          <th style="padding:10px 12px; text-align:right;">Action</th>
        </tr>
      </thead>
      <tbody>
  `;

  filtered.forEach((a, idx) => {
    const isHi = a.is_high_pivot;
    const isMaj = a.pivot_type === 'maj_ut_top' || a.pivot_type === 'maj_dt_low';
    const isHighProb = Number(a.prob_pct) >= 55;
    const badgeColor = isHighProb ? (isHi ? '#f43f5e' : '#10b981') : (isMaj ? '#fbbf24' : (isHi ? '#fb923c' : '#38bdf8'));
    const rowBg = idx % 2 === 0 ? 'rgba(11,17,30,0.6)' : 'rgba(15,23,42,0.6)';

    const tp = a.trade_plan || a;
    const rawBarTime = (tp.bar_time || a.bar_time || a.time_et || a.date || '').replace(/^\d{4}-/, '');
    const detSfx = (a.time_et && !rawBarTime.includes(a.time_et)) ? ` (${a.time_et})` : '';
    const timeTag = rawBarTime ? `${rawBarTime}${detSfx}` : '--';
    const tf = a.timeframe ? String(a.timeframe).toUpperCase() : '1D';

    let planSnippet = '';
    const detP = tp.trigger_price || tp.entry_px || tp.entry_price || a.trigger_price;
    const extP = tp.extreme_price || a.extreme_price;
    const mfeP = tp.pred_mfe_pts;
    const maeP = tp.pred_mae_pts;
    const parts = [];
    if (detP) parts.push(`Trigger: <b style="color:#38bdf8;">$${Number(detP).toFixed(1)}</b>`);
    if (extP) parts.push(`Extreme: <b style="color:#fbbf24;">$${Number(extP).toFixed(1)}</b>`);
    if (mfeP) parts.push(`MFE: <b style="color:#34d399;">+${Number(mfeP).toFixed(1)}pt</b>`);
    if (maeP) parts.push(`MAE: <b style="color:#f87171;">-${Number(maeP).toFixed(1)}pt</b>`);
    if (parts.length > 0) {
      planSnippet = parts.join(' · ');
    } else {
      planSnippet = `<span style="color:#64748b;">${a.message || 'Real-time pivot extreme reached'}</span>`;
    }

    const isWlRow = !!(a.is_wickless || a.model_mode === 'wickless');
    const rowMode = isWlRow ? 'wickless' : 'current';
    html += `
      <tr style="background:${rowBg}; border-bottom:1px solid #162236; cursor:pointer;" onclick="loadAlertItem('${a.symbol}', '${a.timeframe || ''}', '${rowMode}', ${Number(a.prob_pct) || 0})">
        <td style="padding:10px 12px; color:#94a3b8; font-family:monospace; white-space:nowrap;">${timeTag}</td>
        <td style="padding:10px 12px; font-weight:900; color:#fff; font-size:13px;">${a.symbol}</td>
        <td style="padding:10px 12px;"><span style="font-size:10px; font-weight:800; padding:2px 6px; border-radius:4px; background:#1e293b; color:#38bdf8; border:1px solid rgba(56,189,248,0.3);">${tf}</span></td>
        <td style="padding:10px 12px; font-weight:800; color:${badgeColor};">${a.pivot_label}</td>
        <td style="padding:10px 12px;"><span style="display:inline-block; font-size:11px; font-weight:800; padding:2px 7px; border-radius:10px; background:rgba(255,255,255,0.06); color:${badgeColor}; border:1px solid ${badgeColor};">${Number(a.prob_pct).toFixed(0)}%</span></td>
        <td style="padding:10px 12px; font-weight:700; color:#f1f5f9;">$${Number(a.bar_price).toFixed(2)}</td>
        <td style="padding:10px 12px; font-size:11px;">${planSnippet}</td>
        <td style="padding:10px 12px; text-align:right;">
          <button class="btn btn-emerald" style="padding:3px 9px; font-size:10px; font-weight:800;" onclick="event.stopPropagation(); loadAlertItem('${a.symbol}', '${a.timeframe || ''}', '${rowMode}', ${Number(a.prob_pct) || 0})">📈 View Chart</button>
        </td>
      </tr>
    `;
  });

  html += `</tbody></table>`;
  tableWrap.innerHTML = html;
}

function applyDevelopingBarToCurrentChart() {
  if (!twsLiveState.enabled || isRatioMode || !candleSeries || !currentChartData) return;
  const devBar = (twsLiveState.developing_bars || {})[partA];
  if (!devBar || !devBar.date) return;

  if (currentChartData.is_intraday) {
    const piv = (twsLiveState.pivot_scores || {})[partA] || {};
    let tfInfo = null;
    if (piv.nq_intraday) {
      currentChartData.nq_intraday = piv.nq_intraday;
      tfInfo = (piv.nq_intraday.timeframes || {})[chartInterval];
      if (tfInfo && tfInfo.trade_plan) {
        currentChartData.active_trade_plan = tfInfo.trade_plan;
      }
    }
    const bars = currentChartData.bars || [];
    const lastChartBarTime = bars.length ? Number(bars[bars.length - 1].time) : 0;
    const liveCandle = tfInfo && tfInfo.last_bar_ohlcv ? tfInfo.last_bar_ohlcv : null;
    const stepSec = chartInterval === '5m' ? 300 : (chartInterval === '15m' ? 900 : (chartInterval === '1h' ? 3600 : 14400));

    if (liveCandle && Number(liveCandle.time) > 0) {
      const liveTs = Number(liveCandle.time);
      // If more than 1 bar interval has elapsed since the chart's last bar, reload full series preserving viewport
      if (lastChartBarTime > 0 && liveTs > lastChartBarTime + stepSec) {
        const nowMs = Date.now();
        if (!window._lastIntradayReloadMs || (nowMs - window._lastIntradayReloadMs) > 15000) {
          window._lastIntradayReloadMs = nowMs;
          loadChart(false, true);
          return;
        }
      }
      if (liveTs >= lastChartBarTime) {
        try {
          const hasLiveTick = Number(devBar.close) > 0 && devBar.source !== 'Datastore-EOD' && !devBar.stale;
          const tickClose = hasLiveTick ? Number(devBar.close) : Number(liveCandle.close);
          const barO = Number(liveCandle.open);
          const barH = Math.max(Number(liveCandle.high), tickClose);
          const barL = Math.min(Number(liveCandle.low), tickClose);
          const barC = tickClose;
          const newIntradayBar = {
            time: liveTs,
            open: barO,
            high: barH,
            low: barL,
            close: barC,
          };
          candleSeries.update(newIntradayBar);
          if (bars.length && Number(bars[bars.length - 1].time) === liveTs) {
            bars[bars.length - 1] = newIntradayBar;
          } else if (!bars.length || liveTs > lastChartBarTime) {
            bars.push(newIntradayBar);
          }
          if (volumeSeries) {
            volumeSeries.update({
              time: liveTs,
              value: Number(liveCandle.volume || 0),
              color: barC >= barO ? 'rgba(16, 185, 129, 0.42)' : 'rgba(239, 68, 68, 0.42)',
            });
          }
        } catch (e) {}
      }
    } else if (bars.length && Number(devBar.close) > 0 && devBar.source !== 'Datastore-EOD' && !devBar.stale) {
      try {
        const lastB = bars[bars.length - 1];
        const tickC = Number(devBar.close);
        const updB = {
          time: Number(lastB.time),
          open: Number(lastB.open),
          high: Math.max(Number(lastB.high), tickC),
          low: Math.min(Number(lastB.low), tickC),
          close: tickC,
        };
        candleSeries.update(updB);
        bars[bars.length - 1] = updB;
      } catch (e) {}
    }

    if (currentChartData.performance_a && Number(devBar.close) > 0 && devBar.source !== 'Datastore-EOD') {
      currentChartData.performance_a.last_close = Number(devBar.close);
      currentChartData.performance_a.last_date = tfInfo && tfInfo.last_bar ? tfInfo.last_bar : devBar.date;
    }
    renderInfoPanel(currentChartData);
    renderEPMarkers();
    updateHeaderDevelopingBarBadge();
    return;
  }

  const bars = currentChartData.bars || [];
  const lastChartBarDate = bars.length ? bars[bars.length - 1].time : '';

  try {
    const newBarObj = {
      time: devBar.date,
      open: Number(devBar.open),
      high: Number(devBar.high),
      low: Number(devBar.low),
      close: Number(devBar.close),
    };
    candleSeries.update(newBarObj);
    if (bars.length && bars[bars.length - 1].time === devBar.date) {
      bars[bars.length - 1] = newBarObj;
    } else if (!bars.length || devBar.date > lastChartBarDate) {
      bars.push(newBarObj);
    }
    if (volumeSeries) {
      volumeSeries.update({
        time: devBar.date,
        value: Number(devBar.volume || 0),
        color: Number(devBar.close) >= Number(devBar.open) ? 'rgba(16, 185, 129, 0.42)' : 'rgba(239, 68, 68, 0.42)',
      });
    }
  } catch (e) {}

  // Update right-hand performance & live ML pivot scores in-place without resetting chart pan/zoom
  const piv = (twsLiveState.pivot_scores || {})[partA] || {};
  if (piv.nq_intraday) {
    currentChartData.nq_intraday = piv.nq_intraday;
    currentChartData.active_trade_plan = piv.nq_intraday.best_trade_plan || currentChartData.active_trade_plan;
  }
  if (currentChartData.performance) {
    currentChartData.performance.close = Number(devBar.close);
    currentChartData.performance.last_date = devBar.date;
    if (devBar.ret_1d_pct !== undefined) {
      currentChartData.performance.ret_1d = Number(devBar.ret_1d_pct);
    }
  }
  if (currentChartData.exhaustion && piv.scores) {
    currentChartData.exhaustion.pivots_current = Object.assign(
      {},
      currentChartData.exhaustion.pivots_current || {},
      piv.scores,
    );
    if (piv.top_prob_pct !== undefined) {
      currentChartData.exhaustion.current_prob_pct = Number(piv.top_prob_pct);
    }
    if (currentChartData.exhaustion._byDate) {
      currentChartData.exhaustion._byDate[devBar.date] = Object.assign(
        {},
        currentChartData.exhaustion._byDate[devBar.date] || { time: devBar.date, regime: piv.regime || 'UT' },
        piv.scores,
      );
    }
  }
  renderInfoPanel(currentChartData);
  updateHeaderDevelopingBarBadge();

  // Only fetch full chart indicators if a brand-new trading day's bar date was just appended for the first time,
  // and even then pass preserveViewport=true so user pan and zoom are never reset
  if (lastChartBarDate && lastChartBarDate !== devBar.date) {
    loadChart(false, true);
  }
}

function applyTwsLivePollPayload(data, allowSound = true) {
  if (!data) return;
  twsLiveState.enabled = !!data.enabled;
  twsLiveState.status = data.status || {};
  twsLiveState.developing_bars = data.developing_bars || {};
  twsLiveState.pivot_scores = data.pivot_scores || {};
  twsLiveState.alerts = data.alerts || [];

  let hasRegularAlert = false;
  let hasWicklessAlert = false;
  let hasMajorAlert = false;
  (twsLiveState.alerts || []).forEach(a => {
    if (a && a.id && !twsLiveState.seenAlertIds.has(a.id)) {
      twsLiveState.seenAlertIds.add(a.id);
      if (!twsLiveState.isInitialSync) {
        const devB = (twsLiveState.developing_bars || {})[a.symbol || partA];
        if (devB && devB.stale) return;
        if (a.is_live_bar_triggered === false || a.is_current_bar === false) return;
        const isWicklessAlert = !!(a.is_wickless || (a.pivot_type && String(a.pivot_type).includes('WL')) || (String(a.message || '').includes('Wickless')));
        if (isWicklessAlert) {
          hasWicklessAlert = true;
          const dir = a.direction || (a.is_high_pivot || String(a.pivot_type || '').includes('High') ? 'SHORT' : 'LONG');
          if (allowSound) {
            playSpecialWicklessSound(dir);
          }
          showWicklessToastNotification(a.symbol || partA, a.timeframe || chartInterval, a, dir);
          recordFuturesWicklessDetection({
            symbol: a.symbol || partA,
            interval: a.timeframe || chartInterval,
            pivot_type: a.pivot_type || (dir === 'SHORT' ? 'WL High' : 'WL Low'),
            direction: dir,
            exact_detection_level: a.trigger_price || a.extreme_price || a.entry_price || a.close,
            touch_time_et: a.time_et || a.earliest_time || '',
            bar_time: a.bar_time || a.date,
            prob_pct: a.prob_pct,
            threshold_pct: a.threshold_pct,
            current_price: a.close,
            source: 'TWS Live Stream Alert'
          });
        } else {
          hasRegularAlert = true;
          if (a.pivot_type === 'maj_ut_top' || a.pivot_type === 'maj_dt_low' || a.timeframe) {
            hasMajorAlert = true;
          }
        }
      }
    }
  });
  twsLiveState.isInitialSync = false;

  if (hasRegularAlert && !hasWicklessAlert && allowSound) {
    playPivotAlertSound(hasMajorAlert);
    try {
      if ('Notification' in window && Notification.permission === 'granted' && twsLiveState.alerts.length > 0) {
        const topA = twsLiveState.alerts[0];
        new Notification(`🚨 ML Pivot Alert: ${topA.symbol}`, { body: topA.message });
      }
    } catch (e) {}
  }

  updateTwsPollStatusUI();
  renderTwsAlertBanner();
  renderWatchlistItems();
  applyDevelopingBarToCurrentChart();

  if (twsLiveState.enabled && !twsLiveState.pollTimer) {
    twsLiveState.pollTimer = setInterval(fetchTwsLivePollState, 4000);
  } else if (!twsLiveState.enabled && twsLiveState.pollTimer) {
    clearInterval(twsLiveState.pollTimer);
    twsLiveState.pollTimer = null;
  }
}

async function syncTwsLivePollStatus() {
  try {
    const res = await fetch('/api/tws_live_poll');
    const data = await res.json();
    applyTwsLivePollPayload(data, false);
  } catch (e) {}
}

async function fetchTwsLivePollState() {
  if (!twsLiveState.enabled) return;
  try {
    const res = await fetch('/api/tws_live_poll');
    const data = await res.json();
    applyTwsLivePollPayload(data, true);
  } catch (e) {}
}

async function toggleTwsLivePolling(enabled) {
  const threshEl = document.getElementById('cfg_climax_thresh');
  const threshold = threshEl ? Math.max(20, Math.min(90, parseFloat(threshEl.value) || 50)) : 50;
  const auto_threshold = !!(document.getElementById('cfg_auto_vol_thresh')?.checked);
  const thresholds_by_model = getEffectivePivotThresholds();
  const mvEl = document.getElementById('cfg_pivot_model_ver');
  const model_ver = mvEl ? mvEl.value : 'v3';
  const badge = document.getElementById('tws_poll_status_badge');
  twsLiveState.enabled = !!enabled;
  if (badge && enabled) {
    badge.textContent = '⏳ Connecting TWS...';
    badge.style.color = '#38bdf8';
  } else if (!enabled) {
    updateTwsPollStatusUI();
  }
  if (enabled && !twsLiveState.pollTimer) {
    twsLiveState.pollTimer = setInterval(fetchTwsLivePollState, 3500);
  } else if (!enabled && twsLiveState.pollTimer) {
    clearInterval(twsLiveState.pollTimer);
    twsLiveState.pollTimer = null;
  }
  try {
    if (enabled && 'Notification' in window && Notification.permission === 'default') {
      Notification.requestPermission().catch(() => {});
    }
  } catch (e) {}

  try {
    const res = await fetch('/api/tws_live_poll', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'toggle',
        enabled: !!enabled,
        threshold,
        thresholds_by_model,
        auto_threshold,
        model_ver,
        group_id: watchlistsState.active_group_id || '',
      }),
    });
    const data = await res.json();
    applyTwsLivePollPayload(data, true);
    loadChart(false, true);
  } catch (e) {
    console.error('Failed to toggle TWS polling:', e);
    updateTwsPollStatusUI();
  }
}

async function triggerTwsPollNow() {
  const threshEl = document.getElementById('cfg_climax_thresh');
  const threshold = threshEl ? Math.max(20, Math.min(90, parseFloat(threshEl.value) || 50)) : 50;
  const auto_threshold = !!(document.getElementById('cfg_auto_vol_thresh')?.checked);
  const thresholds_by_model = getEffectivePivotThresholds();
  const mvEl = document.getElementById('cfg_pivot_model_ver');
  const model_ver = mvEl ? mvEl.value : 'v3';
  const badge = document.getElementById('tws_poll_status_badge');
  if (badge) {
    badge.textContent = '⏳ Polling TWS...';
    badge.style.color = '#38bdf8';
  }
  try {
    const res = await fetch('/api/tws_live_poll', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        action: 'poll_now',
        threshold,
        thresholds_by_model,
        auto_threshold,
        model_ver,
        group_id: watchlistsState.active_group_id || '',
      }),
    });
    const data = await res.json();
    applyTwsLivePollPayload(data, true);
    loadChart(false, true);
  } catch (e) {
    console.error('Failed manual TWS poll:', e);
    updateTwsPollStatusUI();
  }
}

async function loadCatalog(query = '') {
  const url = query ? `/api/catalog?q=${encodeURIComponent(query)}&limit=2500` : '/api/catalog?limit=2500';
  const res = await fetch(url);
  const data = await res.json();
  if (!query) {
    catalogData = data;
    const stockTabCountEl = document.getElementById('stock_tab_count');
    if (stockTabCountEl && data && data.counts) {
      const n = data.counts.stocks || (data.stocks ? data.stocks.length : 0);
      stockTabCountEl.textContent = n >= 1000 ? (n / 1000).toFixed(1) + 'k' : n;
    }
  }
  renderExplorerItems();
  return data;
}

async function loadWatchlists() {
  const res = await fetch('/api/watchlists');
  watchlistsState = await res.json();
  renderWatchlistGroupSelect();
  renderWatchlistItems();
}

// ============================================================================
// Left Pane: Watchlists & Universe Explorer
// ============================================================================
function switchLeftTab(tab) {
  leftTab = tab;
  document.getElementById('ltab_watchlists').classList.toggle('active', tab === 'watchlists');
  document.getElementById('ltab_explorer').classList.toggle('active', tab === 'explorer');
  const ltabAlerts = document.getElementById('ltab_alerts');
  if (ltabAlerts) ltabAlerts.classList.toggle('active', tab === 'alerts');

  document.getElementById('view_watchlists').style.display = tab === 'watchlists' ? 'flex' : 'none';
  document.getElementById('view_explorer').style.display = tab === 'explorer' ? 'flex' : 'none';
  const vAlerts = document.getElementById('view_alerts');
  if (vAlerts) vAlerts.style.display = tab === 'alerts' ? 'flex' : 'none';

  if (tab === 'explorer') renderExplorerItems();
  if (tab === 'alerts') renderTwsAlertTab();
}

function renderWatchlistGroupSelect() {
  const sel = document.getElementById('wl_group_select');
  sel.innerHTML = '';
  (watchlistsState.groups || []).forEach(g => {
    const opt = document.createElement('option');
    opt.value = g.id;
    opt.textContent = `${g.name} (${(g.items || []).length})`;
    if (g.id === watchlistsState.active_group_id) opt.selected = true;
    sel.appendChild(opt);
  });
}

function getActiveWatchlistGroup() {
  return (watchlistsState.groups || []).find(g => g.id === watchlistsState.active_group_id) || (watchlistsState.groups || [])[0];
}

function onWatchlistGroupChange() {
  watchlistsState.active_group_id = document.getElementById('wl_group_select').value;
  fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'save_all', active_group_id: watchlistsState.active_group_id })
  }).then(() => {
    if (twsLiveState && twsLiveState.enabled) {
      triggerTwsPollNow();
    }
  });
  renderWatchlistItems();
}

function openNqWatchlistTimeframe(sym, tf, ev) {
  if (ev) ev.stopPropagation();
  partA = sym;
  isRatioMode = false;
  partB = '';
  selectedNqCardTf = tf;
  syncRatioHeaderUI();
  setChartInterval(tf);
}

function renderWatchlistItems() {
  const container = document.getElementById('wl_items_container');
  const grp = getActiveWatchlistGroup();
  if (!grp) {
    container.innerHTML = '<div style="padding:14px; color:var(--muted);">No watchlist selected.</div>';
    return;
  }
  const term = (document.getElementById('wl_filter_input').value || '').trim().toUpperCase();
  const flagFilter = document.getElementById('wl_flag_filter').value;
  const activeChartId = getActiveChartIdentifier();
  const isAutoThr = !!(document.getElementById('cfg_auto_vol_thresh')?.checked);
  const thrMap = getEffectivePivotThresholds();

  const items = (grp.items || []).filter(it => {
    if (flagFilter !== 'all' && (it.flag || 'none') !== flagFilter) return false;
    if (!term) return true;
    const termEq = term.replace(/-/g, '=');
    const idUp = (it.id || '').toUpperCase();
    const nameUp = (it.name || '').toUpperCase();
    const notesUp = (it.notes || '').toUpperCase();
    return idUp.includes(term) || idUp.includes(termEq) || nameUp.includes(term) || nameUp.includes(termEq) || notesUp.includes(term);
  });

  if (!items.length) {
    const cleanSym = term.replace(/-F$/, '=F') === 'GC' ? 'GC=F' : (term.replace(/-F$/, '=F') === 'NQ' ? 'NQ=F' : term.replace(/-F$/, '=F'));
    const addBtnHtml = term ? `<div style="margin-top:10px;"><button class="btn primary" onclick="quickAddItemToWatchlist('${cleanSym.replace(/'/g, "\\'")}', ''); document.getElementById('wl_filter_input').value='';">➕ Add "${cleanSym}" to Watchlist</button></div>` : '';
    container.innerHTML = `<div style="padding:16px; color:var(--muted); text-align:center;">No items in this watchlist match "${term}".${addBtnHtml}<div style="margin-top:8px; font-size:11px;">Or use Universe Explorer / ⭐ + Watchlist above.</div></div>`;
    return;
  }

  container.innerHTML = '';
  items.forEach(it => {
    const row = document.createElement('div');
    row.className = 'wl-item' + (it.id === activeChartId ? ' active' : '');
    const liveBar = twsLiveState.enabled ? ((twsLiveState.developing_bars || {})[it.id] || it.live_bar) : null;
    const livePiv = twsLiveState.enabled ? ((twsLiveState.pivot_scores || {})[it.id] || it.live_pivot) : null;
    const nqIntra = (livePiv && livePiv.nq_intraday) || it.nq_intraday || null;

    const r1d = (liveBar && liveBar.ret_1d_pct !== undefined) ? liveBar.ret_1d_pct : it.ret_1d;
    const r1m = it.ret_1m;
    const r1dStr = (r1d !== undefined && r1d !== null) ? `${r1d >= 0 ? '+' : ''}${Number(r1d).toFixed(1)}%` : '';
    const r1mStr = (r1m !== undefined && r1m !== null) ? `${r1m >= 0 ? '+' : ''}${Number(r1m).toFixed(1)}%` : '';
    const flagCls = `flag-${it.flag || 'none'}`;
    const typeCls = `type-${it.type || 'stock'}`;

    let pivotBadgeHtml = '';
    if (nqIntra && nqIntra.timeframes) {
      const tfBadges = [];
      ['5m', '15m', '1h', '4h'].forEach(tfKey => {
        const tfObj = nqIntra.timeframes[tfKey];
        if (!tfObj || !tfObj.trade_plan) return;
        const tp = tfObj.trade_plan;
        const pVal = Math.round(Number(tfObj.active_prob_pct || tp.prob_pct || 0));
        const isHi = !!tfObj.active_is_high_pivot;
        const isTrig = pVal >= 50;
        const bg = isTrig ? (isHi ? 'rgba(244,63,94,0.22)' : 'rgba(16,185,129,0.22)') : '#111b2c';
        const brd = isTrig ? (isHi ? '#f43f5e' : '#10b981') : '#26354d';
        const clr = isTrig ? (isHi ? '#fda4af' : '#6ee7b7') : '#94a3b8';
        const dirIcon = isHi ? '🔻' : '💎';
        tfBadges.push(
          `<span onclick="openNqWatchlistTimeframe('${it.id.replace(/'/g, "\\'")}', '${tfKey}', event)" style="font-size:8.5px; font-weight:800; padding:1px 4px; border-radius:3px; background:${bg}; border:1px solid ${brd}; color:${clr}; cursor:pointer;" title="${tp.trade_plan_text} (Click to open ${tfKey.toUpperCase()} chart)">${tfKey.toUpperCase()} ${dirIcon}${pVal}%</span>`
        );
      });
      pivotBadgeHtml = tfBadges.join('');
    } else if (livePiv) {
      const pType = livePiv.top_pivot_type || '';
      const pProb = Number(livePiv.top_prob_pct || 0);
      const symThrMap = isAutoThr && livePiv.adr_pct !== undefined
        ? computeVolAdaptiveThresholds(livePiv.adr_pct, livePiv.atr_ratio || 1.0)
        : thrMap;
      const effThr = Number(symThrMap[pType] !== undefined ? symThrMap[pType] : 50);
      if (pProb >= effThr) {
        const pProbRound = Math.round(pProb);
        const isHi = pType === 'ut_high' || pType === 'dt_high' || pType === 'maj_ut_top';
        const isMaj = pType === 'maj_ut_top' || pType === 'maj_dt_low';
        const iconMap = { ut_high: '🔥', ut_low: '💎', dt_high: '🔻', dt_low: '🟢', maj_ut_top: '👑', maj_dt_low: '🚀' };
        const ic = iconMap[pType] || '🚨';
        const bg = isMaj ? 'rgba(251,191,36,0.22)' : (isHi ? 'rgba(251,146,60,0.2)' : 'rgba(56,189,248,0.2)');
        const brd = isMaj ? '#fbbf24' : (isHi ? '#fb923c' : '#38bdf8');
        const clr = isMaj ? '#fde68a' : (isHi ? '#fdba74' : '#7dd3fc');
        pivotBadgeHtml = `<span style="font-size:9px; font-weight:800; padding:1px 5px; border-radius:4px; background:${bg}; border:1px solid ${brd}; color:${clr};" title="Real-Time ML Pivot Detected: ${livePiv.top_pivot_label || pType} (${pProbRound}% ≥ ${effThr}%)">${ic} ${pProbRound}%</span>`;
      }
    }

    const livePriceHtml = liveBar
      ? `<span style="font-size:9px; color:#38bdf8; font-weight:700;">📡 $${Number(liveBar.close).toFixed(2)}</span>`
      : '';

    row.onclick = (e) => {
      if (e.target.closest('.del-btn')) return;
      selectChartIdentifier(it.id);
    };

    const adrBadge = it.adr_pct != null ? `<span style="background:rgba(56,189,248,0.12); color:#38bdf8; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="Daily 20-Day ATR: ${it.adr_pct.toFixed(1)}%">ATR ${it.adr_pct.toFixed(1)}%</span>` : '';
    const ext50Badge = it.ext_sma50_adr != null ? `<span style="background:${it.ext_sma50_adr >= 0 ? 'rgba(52,211,153,0.12)' : 'rgba(244,63,94,0.12)'}; color:${it.ext_sma50_adr >= 0 ? '#34d399' : '#f87171'}; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="50MA ATR Extension: ${it.ext_sma50_adr >= 0 ? '+' : ''}${it.ext_sma50_adr.toFixed(1)}x">${it.ext_sma50_adr >= 0 ? '+' : ''}${it.ext_sma50_adr.toFixed(1)}x 50MA</span>` : '';

    row.innerHTML = `
      <div style="display:flex; align-items:center; gap:7px; min-width:0; flex:1;">
        <span class="flag-dot ${flagCls}"></span>
        <div style="min-width:0; flex:1;">
          <div style="display:flex; align-items:center; gap:4px; flex-wrap:wrap;">
            <span class="type-tag ${typeCls}">${(it.type || 'stk').slice(0,3)}</span>
            <strong style="color:#fff; font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.short_label || it.id}">${it.short_label || it.id}</strong>
            ${pivotBadgeHtml}
            ${adrBadge}
            ${ext50Badge}
          </div>
          <div style="color:var(--muted); font-size:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.notes ? 'Notes: ' + it.notes : (it.name || '')}">
            ${livePriceHtml ? livePriceHtml + ' · ' : ''}${it.notes ? '📝 ' + it.notes : (it.name || '')}
          </div>
        </div>
      </div>
      <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
        ${it.rs_score ? `<span class="rs-badge ${it.rs_score >= 85 ? 'elite' : ''}">RS ${it.rs_score}</span>` : ''}
        <div style="text-align:right; min-width:46px;">
          <div class="${(r1d || 0) >= 0 ? 'pos' : 'neg'}" style="font-weight:700; font-size:11px;">${r1dStr}</div>
          <div style="color:var(--muted); font-size:9px;">1M: ${r1mStr || '--'}</div>
        </div>
        <button class="icon-btn del-btn" style="width:20px; height:20px; font-size:10px;" title="Remove from Watchlist" onclick="removeItemFromWatchlist('${it.id.replace(/'/g, "\\'")}')">✕</button>
      </div>
    `;
    container.appendChild(row);
  });
}

async function createNewWatchlistGroup() {
  const name = prompt('Enter name for new Watchlist Group:', '🚀 Custom Focus List');
  if (!name) return;
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'create_group', name })
  });
  watchlistsState = await res.json();
  renderWatchlistGroupSelect();
  renderWatchlistItems();
}

async function renameCurrentWatchlistGroup() {
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const name = prompt('Rename Watchlist Group:', grp.name);
  if (!name) return;
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'rename_group', group_id: grp.id, name })
  });
  watchlistsState = await res.json();
  renderWatchlistGroupSelect();
}

async function deleteCurrentWatchlistGroup() {
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  if ((watchlistsState.groups || []).length <= 1) {
    alert('Cannot delete the only remaining watchlist group.');
    return;
  }
  if (!confirm(`Delete watchlist "${grp.name}"?`)) return;
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'delete_group', group_id: grp.id })
  });
  watchlistsState = await res.json();
  renderWatchlistGroupSelect();
  renderWatchlistItems();
  if (twsLiveState && twsLiveState.enabled) {
    triggerTwsPollNow();
  }
}

async function addCurrentChartToWatchlist() {
  const id = getActiveChartIdentifier();
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      action: 'add_item',
      group_id: grp.id,
      id: id,
      name: currentChartData && currentChartData.asset ? currentChartData.asset.name : id
    })
  });
  watchlistsState = await res.json();
  renderWatchlistGroupSelect();
  renderWatchlistItems();
  syncWatchlistItemNotesUI();
  if (twsLiveState && twsLiveState.enabled) {
    triggerTwsPollNow();
  }
}

async function removeItemFromWatchlist(id) {
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'remove_item', group_id: grp.id, id })
  });
  watchlistsState = await res.json();
  if (twsLiveState) {
    if (twsLiveState.developing_bars) delete twsLiveState.developing_bars[id];
    if (twsLiveState.pivot_scores) delete twsLiveState.pivot_scores[id];
    if (Array.isArray(twsLiveState.alerts)) {
      twsLiveState.alerts = twsLiveState.alerts.filter(a => a.symbol !== id);
    }
    if (twsLiveState.enabled) {
      syncTwsLivePollStatus();
    } else {
      renderTwsPollControlBar();
      renderTwsPivotAlertBanner();
    }
  }
  renderWatchlistGroupSelect();
  renderWatchlistItems();
}

async function setItemFlag(flag) {
  const id = getActiveChartIdentifier();
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const exists = (grp.items || []).some(i => i.id === id);
  if (!exists) {
    await addCurrentChartToWatchlist();
  }
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'update_item', group_id: grp.id, id, flag })
  });
  watchlistsState = await res.json();
  renderWatchlistItems();
}

async function saveItemNotes() {
  const id = getActiveChartIdentifier();
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const notes = document.getElementById('info_item_notes').value;
  const exists = (grp.items || []).some(i => i.id === id);
  if (!exists) {
    await addCurrentChartToWatchlist();
  }
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'update_item', group_id: grp.id, id, notes })
  });
  watchlistsState = await res.json();
  renderWatchlistItems();
}

function syncWatchlistItemNotesUI() {
  const id = getActiveChartIdentifier();
  const grp = getActiveWatchlistGroup();
  const match = grp ? (grp.items || []).find(i => i.id === id) : null;
  document.getElementById('info_item_notes').value = match ? (match.notes || '') : '';
  document.getElementById('info_wl_membership').textContent = match ? `In "${grp.name}"` : 'Not in active list';
}

function exportWatchlistTradingView() {
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const syms = (grp.items || [])
    .filter(it => it.type === 'stock' || it.type === 'etf')
    .map(it => it.id);
  if (!syms.length) {
    alert('No standard ticker symbols in this watchlist to export.');
    return;
  }
  const text = syms.join(', ');
  navigator.clipboard.writeText(text).then(() => {
    alert(`Copied ${syms.length} symbols from "${grp.name}" to clipboard for TradingView:\n\n${text}`);
  });
}

// ============================================================================
// Universe Explorer (SPDR ETFs / Sectors / Themes / Stocks) & Group Drilldown
// ============================================================================
let groupViewFilter = 'leaderboard'; // 'leaderboard' | 'emerging' | 'headwind'
let groupSortKey = 'score'; // 'score' | 'ret_1d' | 'ret_1w' | 'ret_1m' | 'ret_3m' | 'ret_ytd'
let groupSortAsc = false;

let currentDdGroup = '';
let currentDdKind = 'theme';
let currentDdStocks = [];
let currentDdInfo = {};
let ddSortKey = 'w1';
let ddSortAsc = false;

let stockContractionFilter = false;
let stockContractionType = 'all';
let stockContractionMaxRatio = 0.85;
let stockSortKey = 'rs_score'; // 'rs_score' | 'ret_1d' | 'ret_3w' | 'ret_3m' | 'since_date' | 'max_ratio' | 'age_bars' | 'adr_pct'
let stockSortAsc = false;
let selectedSinceDate = '';
let activeBaselineDate = '';
let sinceReturnsData = null;
let isFetchingSinceReturns = false;

function toggleStockContractionFilter() {
  stockContractionFilter = !stockContractionFilter;
  const btn = document.getElementById('btn_stock_contracting');
  if (btn) btn.classList.toggle('active', stockContractionFilter);
  const selType = document.getElementById('sel_stock_contraction_type');
  const selRatio = document.getElementById('sel_stock_contraction_ratio');
  if (selType) selType.style.display = stockContractionFilter ? 'inline-block' : 'none';
  if (selRatio) selRatio.style.display = stockContractionFilter ? 'inline-block' : 'none';
  if (stockContractionFilter && stockSortKey === 'rs_score') {
    stockSortKey = 'max_ratio';
    stockSortAsc = true;
    updateStockSortUi();
  } else if (!stockContractionFilter && (stockSortKey === 'max_ratio' || stockSortKey === 'age_bars')) {
    stockSortKey = 'rs_score';
    stockSortAsc = false;
    updateStockSortUi();
  }
  renderExplorerItems();
}

function onStockContractionTypeChange() {
  const el = document.getElementById('sel_stock_contraction_type');
  if (el) stockContractionType = el.value;
  renderExplorerItems();
}

function onStockContractionRatioChange() {
  const el = document.getElementById('sel_stock_contraction_ratio');
  if (el) stockContractionMaxRatio = parseFloat(el.value) || 1.0;
  renderExplorerItems();
}

function setStockSortKey(k) {
  if (k === 'since_date') {
    const dateInput = document.getElementById('input_stk_since_date');
    if (dateInput) {
      dateInput.style.display = 'inline-block';
      if (!dateInput.value) {
        const d = new Date();
        d.setDate(d.getDate() - 21);
        dateInput.value = d.toISOString().split('T')[0];
      }
      selectedSinceDate = dateInput.value;
    }
    if (stockSortKey === 'since_date') {
      stockSortAsc = !stockSortAsc;
      updateStockSortUi();
      renderExplorerItems();
      return;
    }
    stockSortKey = 'since_date';
    stockSortAsc = false;
    updateStockSortUi();
    fetchSinceDateReturns(selectedSinceDate);
    return;
  }

  if (stockSortKey === k) {
    stockSortAsc = !stockSortAsc;
  } else {
    stockSortKey = k;
    stockSortAsc = (k === 'max_ratio' || k === 'age_bars');
  }
  updateStockSortUi();
  renderExplorerItems();
}

function onSinceDateChanged(val) {
  if (!val) return;
  selectedSinceDate = val;
  stockSortKey = 'since_date';
  stockSortAsc = false;
  updateStockSortUi();
  fetchSinceDateReturns(val);
}

function fetchSinceDateReturns(dateStr) {
  if (!dateStr || isFetchingSinceReturns) return;
  isFetchingSinceReturns = true;
  const sinceBtn = document.getElementById('sort_stk_since_date');
  if (sinceBtn) sinceBtn.textContent = '⏳...';

  fetch(`/api/returns_since?date=${encodeURIComponent(dateStr)}`)
    .then(r => r.json())
    .then(data => {
      isFetchingSinceReturns = false;
      if (data && data.status === 'ok') {
        activeBaselineDate = data.baseline_date || dateStr;
        sinceReturnsData = data.returns || {};
        if (catalogData && catalogData.stocks) {
          catalogData.stocks.forEach(stk => {
            stk.ret_since = (sinceReturnsData[stk.symbol] != null) ? sinceReturnsData[stk.symbol] : null;
          });
        }
        if (sinceBtn) {
          const shortDate = activeBaselineDate.slice(5);
          sinceBtn.textContent = `Since ${shortDate}`;
        }
        renderExplorerItems();
      } else {
        if (sinceBtn) sinceBtn.textContent = 'Since';
        console.warn('Failed to load returns since:', data ? data.error : 'Unknown error');
      }
    })
    .catch(err => {
      isFetchingSinceReturns = false;
      if (sinceBtn) sinceBtn.textContent = 'Since';
      console.error('Error fetching since date returns:', err);
    });
}

function toggleStockSortDir() {
  stockSortAsc = !stockSortAsc;
  updateStockSortUi();
  renderExplorerItems();
}

function updateStockSortUi() {
  ['rs_score', 'ret_1d', 'ret_3w', 'ret_3m', 'since_date', 'max_ratio', 'age_bars', 'adr_pct'].forEach(k => {
    const btn = document.getElementById(`sort_stk_${k}`);
    if (btn) btn.classList.toggle('active', k === stockSortKey);
  });
  const dateInput = document.getElementById('input_stk_since_date');
  if (dateInput) {
    dateInput.style.display = (stockSortKey === 'since_date' || selectedSinceDate) ? 'inline-block' : 'none';
  }
  const dirBtn = document.getElementById('btn_stk_sort_dir');
  if (dirBtn) dirBtn.textContent = stockSortAsc ? '▲' : '▼';
}

function switchExplorerCategory(cat) {
  explorerCategory = cat;
  ['etf', 'sector', 'theme', 'stock'].forEach(c => {
    const el = document.getElementById(`ex_tab_${c}`);
    if (el) el.classList.toggle('active', c === cat);
  });
  const grpControls = document.getElementById('group_perf_controls');
  if (grpControls) {
    grpControls.style.display = (cat === 'sector' || cat === 'theme') ? 'flex' : 'none';
  }
  const stkControls = document.getElementById('stock_perf_controls');
  if (stkControls) {
    stkControls.style.display = (cat === 'stock') ? 'flex' : 'none';
  }
  closeExplorerDrilldown();
  renderExplorerItems();
}

function setGroupViewFilter(v) {
  groupViewFilter = v;
  ['leaderboard', 'emerging', 'headwind'].forEach(f => {
    const btn = document.getElementById(`btn_grp_view_${f}`);
    if (btn) btn.classList.toggle('active', f === v);
  });
  renderExplorerItems();
}

function setGroupSortKey(k) {
  if (groupSortKey === k) {
    groupSortAsc = !groupSortAsc;
  } else {
    groupSortKey = k;
    groupSortAsc = false;
  }
  updateGroupSortUi();
  renderExplorerItems();
}

function toggleGroupSortDir() {
  groupSortAsc = !groupSortAsc;
  updateGroupSortUi();
  renderExplorerItems();
}

function updateGroupSortUi() {
  ['score', 'ret_1d', 'ret_1w', 'ret_1m', 'ret_3m', 'ret_ytd'].forEach(k => {
    const btn = document.getElementById(`sort_grp_${k}`);
    if (btn) btn.classList.toggle('active', k === groupSortKey);
  });
  const dirBtn = document.getElementById('btn_grp_sort_dir');
  if (dirBtn) dirBtn.textContent = groupSortAsc ? '▲' : '▼';
}

let explorerSearchTimer = null;
function onExplorerSearch() {
  clearTimeout(explorerSearchTimer);
  const q = document.getElementById('explorer_search').value.trim();
  if (explorerCategory === 'stock' && q.length >= 1) {
    explorerSearchTimer = setTimeout(async () => {
      let url = `/api/catalog?q=${encodeURIComponent(q)}&type=stock&limit=300`;
      if (stockContractionFilter) {
        url += `&contracting=1&contraction_type=${stockContractionType}&max_ratio=${stockContractionMaxRatio}`;
      }
      const data = await fetch(url).then(r => r.json());
      renderExplorerListData(data.stocks || []);
    }, 150);
  } else {
    renderExplorerItems();
  }
}

function renderExplorerItems() {
  const q = (document.getElementById('explorer_search').value || '').trim().toUpperCase();
  const qEq = q.replace(/-/g, '=');
  let list = [];
  if (explorerCategory === 'etf') list = catalogData.etfs || [];
  else if (explorerCategory === 'sector') list = catalogData.sectors || [];
  else if (explorerCategory === 'theme') list = catalogData.themes || [];
  else list = catalogData.stocks || [];

  if (explorerCategory === 'sector' || explorerCategory === 'theme') {
    // 1. Filter by groupViewFilter (Leaderboard vs Emerging vs Headwind)
    if (groupViewFilter === 'emerging') {
      list = list.filter(it => (it.score >= 65 && it.badge_type !== 'veto') || (it.archetype && (it.archetype.includes('Surge') || it.archetype.includes('Power') || it.archetype.includes('Persistence'))));
    } else if (groupViewFilter === 'headwind') {
      list = list.filter(it => it.badge_type === 'veto' || (it.archetype && it.archetype.includes('Headwind')) || it.score < 35);
    }

    // 2. Sort by groupSortKey
    list = [...list].sort((a, b) => {
      let vA = a[groupSortKey];
      let vB = b[groupSortKey];
      if (typeof vA === 'string') {
        return groupSortAsc ? (vA || '').localeCompare(vB || '') : (vB || '').localeCompare(vA || '');
      }
      vA = vA != null ? vA : -999999;
      vB = vB != null ? vB : -999999;
      return groupSortAsc ? vA - vB : vB - vA;
    });

    const countLabel = document.getElementById('grp_filter_count_label');
    if (countLabel) {
      countLabel.textContent = `${list.length} ${explorerCategory === 'sector' ? 'Sectors' : 'Themes'}`;
    }
  } else if (explorerCategory === 'stock') {
    if (stockContractionFilter) {
      list = list.filter(it => it.contraction && it.contraction.is_contracting && it.contraction.is_active);
      if (stockContractionType !== 'all') {
        list = list.filter(it => String(it.contraction.type_code) === stockContractionType);
      }
      list = list.filter(it => (it.contraction.max_ratio || 1.0) <= stockContractionMaxRatio);
    }

    list = [...list].sort((a, b) => {
      let vA, vB;
      if (stockSortKey === 'max_ratio') {
        vA = a.contraction ? a.contraction.max_ratio : 999;
        vB = b.contraction ? b.contraction.max_ratio : 999;
      } else if (stockSortKey === 'age_bars') {
        vA = a.contraction ? a.contraction.age_bars : 999;
        vB = b.contraction ? b.contraction.age_bars : 999;
      } else if (stockSortKey === 'since_date') {
        vA = a.ret_since;
        vB = b.ret_since;
      } else {
        vA = a[stockSortKey];
        vB = b[stockSortKey];
      }
      if (typeof vA === 'string') {
        return stockSortAsc ? (vA || '').localeCompare(vB || '') : (vB || '').localeCompare(vA || '');
      }
      vA = vA != null ? vA : -999999;
      vB = vB != null ? vB : -999999;
      return stockSortAsc ? vA - vB : vB - vA;
    });

    const countLabel = document.getElementById('stock_filter_count_label');
    if (countLabel) {
      countLabel.textContent = `${list.length} Stocks (${stockContractionFilter ? 'Coiling Now' : 'Active'})`;
    }
  }

  if (q) {
    list = list.filter(it => {
      const idUp = (it.id || '').toUpperCase();
      const nameUp = (it.name || '').toUpperCase();
      const focusUp = (it.focus || '').toUpperCase();
      const secUp = (it.sector || '').toUpperCase();
      const thmUp = (it.theme || '').toUpperCase();
      return idUp.includes(q) || idUp.includes(qEq) || nameUp.includes(q) || nameUp.includes(qEq) || focusUp.includes(q) || secUp.includes(q) || thmUp.includes(q);
    });
  }
  renderExplorerListData(list.slice(0, 300));
}

function renderExplorerListData(list) {
  const container = document.getElementById('explorer_items_container');
  if (!container) return;
  container.innerHTML = '';
  const activeId = getActiveChartIdentifier();

  list.forEach(it => {
    const row = document.createElement('div');
    row.className = 'wl-item' + (it.id === activeId ? ' active' : '');
    const isGroup = it.type === 'sector' || it.type === 'theme';

    row.onclick = (e) => {
      if (e.target.closest('.quick-add-btn') || e.target.closest('.grp-stocks-btn')) return;
      selectChartIdentifier(it.id);
    };

    if (isGroup) {
      const scoreCol = (it.score || 50) >= 80 ? '#10b981' : ((it.score || 50) >= 65 ? '#38bdf8' : ((it.score || 50) >= 50 ? '#f59e0b' : '#ef4444'));
      const archBg = it.badge_type === 'veto' ? 'rgba(239,68,68,0.2)' : (it.badge_type === 'power' ? '#2e1065' : (it.badge_type === 'surge' ? '#064e3b' : '#1e293b'));
      const archCol = it.badge_type === 'veto' ? '#f87171' : (it.badge_type === 'power' ? '#c4b5fd' : (it.badge_type === 'surge' ? '#6ee7b7' : '#94a3b8'));
      const d1 = it.ret_1d != null ? it.ret_1d : 0;
      const w1 = it.ret_1w != null ? it.ret_1w : 0;
      const m1 = it.ret_1m != null ? it.ret_1m : 0;
      const m3 = it.ret_3m != null ? it.ret_3m : 0;

      row.innerHTML = `
        <div style="min-width:0; flex:1;">
          <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px;">
            <span class="type-tag type-${it.type}">${it.type.toUpperCase()}</span>
            <strong style="color:#fff; font-size:11.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.name}">${it.name}</strong>
            <span style="background:${scoreCol}22; color:${scoreCol}; border:1px solid ${scoreCol}44; font-size:9px; font-weight:800; padding:1px 4px; border-radius:3px;" title="Relative Strength / Performance Score: ${it.score || 50}">${it.score || 50}</span>
          </div>
          <div style="display:flex; align-items:center; gap:4px; font-size:9.5px; flex-wrap:nowrap; overflow:hidden;">
            <span style="background:${archBg}; color:${archCol}; font-size:8.5px; padding:1px 4px; border-radius:3px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; max-width:140px;" title="${it.archetype || ''}">${it.archetype || ''}</span>
            <span style="color:#64748b; font-size:9px;">·</span>
            <span class="${d1 >= 0 ? 'pos' : 'neg'}" style="font-size:9px; font-weight:600;" title="1-Day Return">1D:${d1 >= 0 ? '+' : ''}${d1.toFixed(1)}%</span>
            <span class="${w1 >= 0 ? 'pos' : 'neg'}" style="font-size:9px; font-weight:600;" title="1-Week Return">1W:${w1 >= 0 ? '+' : ''}${w1.toFixed(1)}%</span>
            <span class="${m1 >= 0 ? 'pos' : 'neg'}" style="font-size:9px;" title="1-Month Return">1M:${m1 >= 0 ? '+' : ''}${m1.toFixed(1)}%</span>
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:4px; flex-shrink:0;">
          <button class="btn grp-stocks-btn" style="padding:2px 6px; font-size:10px; font-weight:700; background:#162236; color:#38bdf8; border:1px solid rgba(56,189,248,0.4); border-radius:4px; white-space:nowrap;" onclick="event.stopPropagation(); openExplorerGroupStocks('${it.name.replace(/'/g, "\\'")}', '${it.type}')" title="Inspect constituent stocks ranked by performance">🔍 Stocks (${it.member_count || 0})</button>
          <button class="icon-btn quick-add-btn" style="width:22px; height:22px;" title="Add to active Watchlist" onclick="event.stopPropagation(); quickAddItemToWatchlist('${it.id.replace(/'/g, "\\'")}', '${(it.name || '').replace(/'/g, "\\'")}')">⭐</button>
        </div>
      `;
    } else if (it.type === 'etf') {
      const r3w = it.ret_3w != null ? it.ret_3w : (it.ret_1m || 0);
      const r3m = it.ret_3m || 0;
      const adrBadge = it.adr_pct != null ? `<span style="background:rgba(56,189,248,0.12); color:#38bdf8; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="Daily 20-Day ATR: ${it.adr_pct.toFixed(1)}%">ATR ${it.adr_pct.toFixed(1)}%</span>` : '';
      const ext50Badge = it.ext_sma50_adr != null ? `<span style="background:${it.ext_sma50_adr >= 0 ? 'rgba(52,211,153,0.12)' : 'rgba(244,63,94,0.12)'}; color:${it.ext_sma50_adr >= 0 ? '#34d399' : '#f87171'}; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="50MA ATR Extension: ${it.ext_sma50_adr >= 0 ? '+' : ''}${it.ext_sma50_adr.toFixed(1)}x">${it.ext_sma50_adr >= 0 ? '+' : ''}${it.ext_sma50_adr.toFixed(1)}x 50MA</span>` : '';
      const sectorFocus = it.focus || it.sector || it.category || 'ETF';

      row.innerHTML = `
        <div style="min-width:0; flex:1;">
          <div style="display:flex; align-items:center; gap:5px; flex-wrap:wrap; margin-bottom:2px;">
            <span class="type-tag type-${it.type}">${it.type.toUpperCase()}</span>
            <strong style="color:#fff; font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.symbol}">${it.symbol}</strong>
            <span class="etf-sector-badge" style="background:#131c2e; color:#38bdf8; border:1px solid rgba(56,189,248,0.35); font-size:9.5px; font-weight:700; padding:1px 6px; border-radius:3px; cursor:pointer;" onclick="event.stopPropagation(); openExplorerGroupStocks('${it.symbol}', 'etf')" title="Click to view constituent stocks in ${sectorFocus}">
              Sector: ${sectorFocus} ↗
            </span>
            ${adrBadge}
            ${ext50Badge}
          </div>
          <div style="color:var(--muted); font-size:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.name || ''}">
            ${it.name || ''}
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:5px; flex-shrink:0;">
          ${(it.member_count && it.member_count > 0) ? `
            <button class="btn grp-stocks-btn" style="padding:2px 6px; font-size:10px; font-weight:700; background:#162236; color:#38bdf8; border:1px solid rgba(56,189,248,0.4); border-radius:4px; white-space:nowrap;" onclick="event.stopPropagation(); openExplorerGroupStocks('${it.symbol}', 'etf')" title="Inspect ${it.member_count} constituent stocks">
              🔍 Stocks (${it.member_count})
            </button>
          ` : ''}
          <span class="rs-badge ${(it.rs_score || 0) >= 85 ? 'elite' : ''}">RS ${it.rs_score || 50}</span>
          <div style="text-align:right; min-width:50px;">
            <div class="${r3w >= 0 ? 'pos' : 'neg'}" style="font-weight:700; font-size:11px;">3W: ${r3w >= 0 ? '+' : ''}${r3w.toFixed(1)}%</div>
            <div class="${r3m >= 0 ? 'pos' : 'neg'}" style="font-size:9px;">3M: ${r3m >= 0 ? '+' : ''}${r3m.toFixed(1)}%</div>
          </div>
          <button class="icon-btn quick-add-btn" style="width:22px; height:22px;" title="Add to active Watchlist" onclick="event.stopPropagation(); quickAddItemToWatchlist('${it.id.replace(/'/g, "\\'")}', '${(it.name || '').replace(/'/g, "\\'")}')">⭐</button>
        </div>
      `;
    } else {
      const r1d = it.ret_1d != null ? it.ret_1d : 0;
      const r3w = it.ret_3w != null ? it.ret_3w : (it.ret_1m || 0);
      const r3m = it.ret_3m != null ? it.ret_3m : 0;
      const rSince = it.ret_since;

      let topMetricHtml = '';
      let botMetricHtml = '';

      if (stockSortKey === 'ret_1d') {
        topMetricHtml = `<div class="${r1d >= 0 ? 'pos' : 'neg'}" style="font-weight:800; font-size:11px;">1D: ${r1d >= 0 ? '+' : ''}${r1d.toFixed(1)}%</div>`;
        botMetricHtml = `<div class="${r3w >= 0 ? 'pos' : 'neg'}" style="font-size:9px;">3W: ${r3w >= 0 ? '+' : ''}${r3w.toFixed(1)}%</div>`;
      } else if (stockSortKey === 'since_date' && rSince != null) {
        topMetricHtml = `<div class="${rSince >= 0 ? 'pos' : 'neg'}" style="font-weight:800; font-size:11px;" title="Return since ${activeBaselineDate}">Since: ${rSince >= 0 ? '+' : ''}${rSince.toFixed(1)}%</div>`;
        botMetricHtml = `<div class="${r3w >= 0 ? 'pos' : 'neg'}" style="font-size:9px;">3W: ${r3w >= 0 ? '+' : ''}${r3w.toFixed(1)}%</div>`;
      } else if (stockSortKey === 'ret_3m') {
        topMetricHtml = `<div class="${r3m >= 0 ? 'pos' : 'neg'}" style="font-weight:800; font-size:11px;">3M: ${r3m >= 0 ? '+' : ''}${r3m.toFixed(1)}%</div>`;
        botMetricHtml = `<div class="${r3w >= 0 ? 'pos' : 'neg'}" style="font-size:9px;">3W: ${r3w >= 0 ? '+' : ''}${r3w.toFixed(1)}%</div>`;
      } else {
        topMetricHtml = `<div class="${r3w >= 0 ? 'pos' : 'neg'}" style="font-weight:800; font-size:11px;">3W: ${r3w >= 0 ? '+' : ''}${r3w.toFixed(1)}%</div>`;
        botMetricHtml = `<div class="${r3m >= 0 ? 'pos' : 'neg'}" style="font-size:9px;">3M: ${r3m >= 0 ? '+' : ''}${r3m.toFixed(1)}%</div>`;
      }

      const adrBadge = it.adr_pct != null ? `<span style="background:rgba(56,189,248,0.12); color:#38bdf8; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="Daily 20-Day ATR: ${it.adr_pct.toFixed(1)}%">ATR ${it.adr_pct.toFixed(1)}%</span>` : '';
      const ext50Badge = it.ext_sma50_adr != null ? `<span style="background:${it.ext_sma50_adr >= 0 ? 'rgba(52,211,153,0.12)' : 'rgba(244,63,94,0.12)'}; color:${it.ext_sma50_adr >= 0 ? '#34d399' : '#f87171'}; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="50MA ATR Extension: ${it.ext_sma50_adr >= 0 ? '+' : ''}${it.ext_sma50_adr.toFixed(1)}x">${it.ext_sma50_adr >= 0 ? '+' : ''}${it.ext_sma50_adr.toFixed(1)}x 50MA</span>` : '';

      const c = it.contraction;
      let contrBadge = '';
      if (c && c.is_contracting) {
        const cCol = c.type_code === 1 ? '#10b981' : (c.type_code === 3 ? '#38bdf8' : (c.type_code === 4 ? '#f43f5e' : (c.type_code === 2 ? '#f59e0b' : '#a855f7')));
        const shortName = c.type_code === 1 ? `VCP ${c.max_ratio}x` : (c.type_code === 3 ? 'Asc Coil' : (c.type_code === 4 ? 'Desc Coil' : (c.type_code === 2 ? `Funnel ${c.max_ratio}x` : 'Inside Coil')));
        contrBadge = `<span style="background:${cCol}22; color:${cCol}; border:1px solid ${cCol}66; font-size:8.5px; font-weight:800; padding:1px 4px; border-radius:3px; cursor:help;" title="${c.type_name}: ${c.detail} (${c.age_bars}b ago)">🌀 ${shortName}</span>`;
      }

      row.innerHTML = `
        <div style="min-width:0; flex:1;">
          <div style="display:flex; align-items:center; gap:5px; flex-wrap:wrap;">
            <span class="type-tag type-${it.type}">${it.type.toUpperCase()}</span>
            <strong style="color:#fff; font-size:12px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.symbol}">${it.symbol}</strong>
            ${it.member_count ? `<span style="color:var(--muted); font-size:10px;">(${it.member_count})</span>` : ''}
            ${contrBadge}
            ${adrBadge}
            ${ext50Badge}
          </div>
          <div style="color:var(--muted); font-size:10px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="${it.name || ''}">
            ${it.name || ''}
          </div>
        </div>
        <div style="display:flex; align-items:center; gap:6px; flex-shrink:0;">
          <span class="rs-badge ${(it.rs_score || 0) >= 85 ? 'elite' : ''}">RS ${it.rs_score || 50}</span>
          <div style="text-align:right; min-width:52px;">
            ${topMetricHtml}
            ${botMetricHtml}
          </div>
          <button class="icon-btn quick-add-btn" style="width:22px; height:22px;" title="Add to active Watchlist" onclick="event.stopPropagation(); quickAddItemToWatchlist('${it.id.replace(/'/g, "\\'")}', '${(it.name || '').replace(/'/g, "\\'")}')">⭐</button>
        </div>
      `;
    }
    container.appendChild(row);
  });
}

function openExplorerGroupStocks(name, kind) {
  currentDdGroup = name;
  currentDdKind = kind;
  const mainPane = document.getElementById('explorer_main_pane');
  const ddPane = document.getElementById('explorer_drilldown_pane');
  if (mainPane) mainPane.style.display = 'none';
  if (ddPane) ddPane.style.display = 'flex';

  const titleEl = document.getElementById('dd_title');
  const subEl = document.getElementById('dd_subtitle');
  if (titleEl) {
    if (kind === 'etf') {
      const etfItem = (catalogData.etfs || []).find(e => e.symbol === name || e.id === name);
      const focusStr = etfItem && (etfItem.focus || etfItem.sector) ? ` - ${etfItem.focus || etfItem.sector}` : '';
      titleEl.textContent = `${name}${focusStr} (ETF / SECTOR)`;
    } else {
      titleEl.textContent = `${name} (${kind.toUpperCase()})`;
    }
  }
  if (subEl) subEl.textContent = 'Loading constituent stocks...';

  const btnChart = document.getElementById('btn_dd_chart');
  if (btnChart) {
    btnChart.onclick = () => selectChartIdentifier(kind === 'sector' ? ('SECTOR:' + name) : (kind === 'theme' ? ('THEME:' + name) : name));
  }

  const container = document.getElementById('dd_stocks_container');
  if (container) {
    container.innerHTML = '<div style="padding:24px; text-align:center; color:#94a3b8; font-size:11px;">Fetching constituent stocks & performance history...</div>';
  }

  fetch(`/api/group_stocks?group=${encodeURIComponent(name)}&kind=${kind}`)
    .then(r => r.json())
    .then(data => {
      if (!data || !data.stocks) {
        if (container) container.innerHTML = `<div style="padding:20px; color:#f87171;">No constituent stocks found for ${name}.</div>`;
        return;
      }
      currentDdStocks = data.stocks || [];
      currentDdInfo = data.info || {};
      const info = currentDdInfo;
      const scoreCol = (info.score || 50) >= 80 ? '#10b981' : ((info.score || 50) >= 65 ? '#38bdf8' : ((info.score || 50) >= 50 ? '#f59e0b' : '#ef4444'));
      if (subEl) {
        subEl.innerHTML = `Score: <b style="color:${scoreCol};">${info.score || '·'}</b> · ${info.primary_archetype || ''} · <b>${data.count} Stocks</b>`;
      }
      renderDrilldownStocks();
    })
    .catch(e => {
      if (container) container.innerHTML = `<div style="padding:20px; color:#f87171;">Error loading stocks: ${e.message}</div>`;
    });
}

function closeExplorerDrilldown() {
  const mainPane = document.getElementById('explorer_main_pane');
  const ddPane = document.getElementById('explorer_drilldown_pane');
  if (mainPane) mainPane.style.display = 'flex';
  if (ddPane) ddPane.style.display = 'none';
}

function setDdSortKey(k) {
  if (ddSortKey === k) {
    ddSortAsc = !ddSortAsc;
  } else {
    ddSortKey = k;
    ddSortAsc = false;
  }
  updateDdSortUi();
  renderDrilldownStocks();
}

function toggleDdSortDir() {
  ddSortAsc = !ddSortAsc;
  updateDdSortUi();
  renderDrilldownStocks();
}

function updateDdSortUi() {
  ['w1', 'd1', 'm1', 'm3', 'ytd', 'price', 'dvol_m', 'adr_pct', 'ext_sma50_adr'].forEach(k => {
    const btn = document.getElementById(`dd_sort_${k}`);
    if (btn) btn.classList.toggle('active', k === ddSortKey);
  });
  const dirBtn = document.getElementById('btn_dd_sort_dir');
  if (dirBtn) dirBtn.textContent = ddSortAsc ? '▲' : '▼';
}

function renderDrilldownStocks() {
  const container = document.getElementById('dd_stocks_container');
  if (!container) return;
  const q = (document.getElementById('dd_search_input')?.value || '').trim().toUpperCase();

  let list = [...currentDdStocks];
  if (q) {
    list = list.filter(s => (s.symbol || '').toUpperCase().includes(q) || (s.name || '').toUpperCase().includes(q));
  }

  list.sort((a, b) => {
    let vA = a[ddSortKey];
    let vB = b[ddSortKey];
    if (typeof vA === 'string') {
      return ddSortAsc ? (vA || '').localeCompare(vB || '') : (vB || '').localeCompare(vA || '');
    }
    vA = vA != null ? vA : -999999;
    vB = vB != null ? vB : -999999;
    return ddSortAsc ? vA - vB : vB - vA;
  });

  if (!list.length) {
    container.innerHTML = '<div style="padding:20px; text-align:center; color:#64748b; font-size:11px;">No matching stocks.</div>';
    return;
  }

  container.innerHTML = '';
  const activeId = getActiveChartIdentifier();

  list.forEach((s, idx) => {
    const row = document.createElement('div');
    row.className = 'wl-item' + (s.symbol === activeId ? ' active' : '');
    row.onclick = (e) => {
      if (e.target.closest('.quick-add-btn')) return;
      selectChartIdentifier(s.symbol);
    };

    const d1 = s.d1 != null ? s.d1 : null;
    const w1 = s.w1 != null ? s.w1 : null;
    const m1 = s.m1 != null ? s.m1 : null;
    const m3 = s.m3 != null ? s.m3 : null;
    const ytd = s.ytd != null ? s.ytd : null;

    const fmtP = (val, lbl) => {
      if (val == null) return `<span style="color:#64748b;">${lbl}: ·</span>`;
      const c = val >= 0 ? 'pos' : 'neg';
      return `<span class="${c}" style="font-weight:600;">${lbl}: ${val >= 0 ? '+' : ''}${val.toFixed(1)}%</span>`;
    };

    const epBadge = s.ep_count > 0 
      ? `<span style="background:rgba(16,185,129,0.2); color:#34d399; border:1px solid rgba(16,185,129,0.4); font-size:9px; font-weight:800; padding:1px 5px; border-radius:3px;">${s.ep_count} EPs</span>`
      : '';

    const adrBadge = s.adr_pct != null 
      ? `<span style="background:rgba(56,189,248,0.12); color:#38bdf8; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="Daily 20-Day ATR: ${s.adr_pct.toFixed(1)}%">ATR ${s.adr_pct.toFixed(1)}%</span>` 
      : '';
    const ext50Badge = s.ext_sma50_adr != null 
      ? `<span style="background:${s.ext_sma50_adr >= 0 ? 'rgba(52,211,153,0.12)' : 'rgba(244,63,94,0.12)'}; color:${s.ext_sma50_adr >= 0 ? '#34d399' : '#f87171'}; font-size:8.5px; font-weight:700; padding:1px 4px; border-radius:3px;" title="50MA ATR Extension: ${s.ext_sma50_adr >= 0 ? '+' : ''}${s.ext_sma50_adr.toFixed(1)}x">${s.ext_sma50_adr >= 0 ? '+' : ''}${s.ext_sma50_adr.toFixed(1)}x 50MA</span>` 
      : '';

    row.innerHTML = `
      <div style="min-width:0; flex:1;">
        <div style="display:flex; align-items:center; gap:5px; margin-bottom:2px; flex-wrap:wrap;">
          <span style="color:#64748b; font-size:9.5px; width:16px;">${idx + 1}</span>
          <strong style="color:#fff; font-size:12px;" title="${s.name || s.symbol}">${s.symbol}</strong>
          ${s.price != null ? `<span style="color:#cbd5e1; font-size:11px; font-weight:600;">$${s.price.toFixed(2)}</span>` : ''}
          ${epBadge}
          ${adrBadge}
          ${ext50Badge}
        </div>
        <div style="display:flex; align-items:center; gap:6px; font-size:9.5px; flex-wrap:wrap;">
          ${fmtP(d1, '1D')}
          ${fmtP(w1, '1W')}
          ${fmtP(m1, '1M')}
          ${fmtP(m3, '3M')}
          ${fmtP(ytd, 'YTD')}
        </div>
      </div>
      <div style="display:flex; align-items:center; gap:4px; flex-shrink:0;">
        ${s.dvol_m ? `<span style="color:#64748b; font-size:9px;">$${s.dvol_m.toFixed(0)}M</span>` : ''}
        <button class="icon-btn quick-add-btn" style="width:22px; height:22px;" title="Add to active Watchlist" onclick="event.stopPropagation(); quickAddItemToWatchlist('${s.symbol}', '${(s.name || s.symbol).replace(/'/g, "\\'")}')">⭐</button>
      </div>
    `;
    container.appendChild(row);
  });
}

async function quickAddItemToWatchlist(id, name) {
  const grp = getActiveWatchlistGroup();
  if (!grp) return;
  const res = await fetch('/api/watchlists', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action: 'add_item', group_id: grp.id, id, name })
  });
  watchlistsState = await res.json();
  renderWatchlistGroupSelect();
  renderWatchlistItems();
  if (twsLiveState && twsLiveState.enabled) {
    triggerTwsPollNow();
  }
}

// ============================================================================
// Universal Asset & Ratio Selection Logic
// ============================================================================
function getActiveChartIdentifier() {
  if (isRatioMode && partB) {
    return `RATIO:${partA}|${partB}`;
  }
  return partA;
}

function isGcSymbol(sym) {
  const s = String(sym || '').toUpperCase().trim().replace(/-F$/, '=F');
  return s === 'GC=F' || s === 'MGC=F' || s === 'GC' || s === 'MGC';
}

function isClSymbol(sym) {
  const s = String(sym || '').toUpperCase().trim().replace(/-F$/, '=F');
  return s === 'CL=F' || s === 'MCL=F' || s === 'CL' || s === 'MCL';
}

function isBtcSymbol(sym) {
  const s = String(sym || '').toUpperCase().trim().replace(/-F$/, '=F');
  return s === 'BTC=F' || s === 'MBT=F' || s === 'BTC-USD' || s === 'BTC' || s === 'MBT';
}

function isSiSymbol(sym) {
  const s = String(sym || '').toUpperCase().trim().replace(/-F$/, '=F');
  return s === 'SI=F' || s === 'SIL=F' || s === 'SI' || s === 'SIL';
}

function isNqSymbol(sym) {
  const s = String(sym || '').toUpperCase().trim().replace(/-F$/, '=F');
  return s === 'NQ=F' || s === 'MNQ=F' || s === 'NQ' || s === 'MNQ' || isGcSymbol(s) || isClSymbol(s) || isBtcSymbol(s) || isSiSymbol(s);
}

let futuresModelMode = localStorage.getItem('ep_futures_model_mode') || 'wickless';

function setFuturesModelMode(mode) {
  futuresModelMode = mode || 'current';
  try {
    localStorage.setItem('ep_futures_model_mode', futuresModelMode);
  } catch (e) {}
  const mvEl = document.getElementById('cfg_pivot_model_ver');
  if (mvEl) {
    if (futuresModelMode === 'wickless') {
      mvEl.value = 'wickless';
    } else if (futuresModelMode === 'trendlab') {
      mvEl.value = 'trendlab';
    } else if (mvEl.value === 'wickless') {
      mvEl.value = 'v3';
    }
    try {
      localStorage.setItem('ep_wl_pivot_model_ver', mvEl.value);
    } catch (e) {}
  }
  syncFuturesModelModeUI();

  const isWl = (futuresModelMode === 'wickless');
  fetch('/api/tws_live_poll', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      action: 'set',
      futures_model_mode: futuresModelMode,
      use_wickless: isWl,
    }),
  }).then(r => r.json()).then(data => {
    if (data) applyTwsLivePollPayload(data, true);
  }).catch(() => {});

  loadChart(false, true);
}

function syncFuturesModelModeUI() {
  const grp = document.getElementById('futures_model_mode_group');
  const isFut = !isRatioMode && isNqSymbol(partA);
  if (grp) {
    grp.style.display = isFut ? 'inline-flex' : 'none';
  }
  document.getElementById('btn_mode_current')?.classList.toggle('active', futuresModelMode !== 'wickless');
  document.getElementById('btn_mode_wickless')?.classList.toggle('active', futuresModelMode === 'wickless');
}

function syncNqIntervalToolbarUI() {
  const grp = document.getElementById('nq_interval_group');
  const isNq = !isRatioMode && isNqSymbol(partA);
  if (!isNq && chartInterval !== '1d') {
    chartInterval = '1d';
  }
  if (grp) {
    grp.style.display = isNq ? 'inline-flex' : 'none';
  }
  syncFuturesModelModeUI();
  ['1d', '4h', '1h', '15m', '5m'].forEach(k => {
    document.getElementById(`iv_${k}`)?.classList.toggle('active', k === chartInterval);
    document.getElementById(`nq_iv_${k}`)?.classList.toggle('active', k === chartInterval);
  });
}

function setChartInterval(iv) {
  chartInterval = iv || '1d';
  if (chartInterval !== '1d') {
    selectedNqCardTf = chartInterval;
  }
  syncNqIntervalToolbarUI();
  loadChart(true);
}

function fmtChartTimeLabel(t) {
  if (typeof t === 'number') {
    const d = new Date(t * 1000);
    return d.toISOString().slice(0, 16).replace('T', ' ');
  }
  return String(t || '');
}

function compareChartTime(a, b) {
  if (typeof a === 'number' && typeof b === 'number') return a - b;
  return String(a || '').localeCompare(String(b || ''));
}

function selectChartIdentifier(id, optionalInterval = null) {
  if (id.toUpperCase().startsWith('RATIO:')) {
    const body = id.slice(6);
    const parts = body.includes('|') ? body.split('|') : body.split('/');
    partA = parts[0] || 'SPY';
    partB = parts[1] || 'SPY';
    isRatioMode = true;
  } else {
    partA = id;
    if (!isRatioMode) partB = '';
  }
  if (optionalInterval && isNqSymbol(partA) && !isRatioMode) {
    chartInterval = optionalInterval;
    if (optionalInterval !== '1d') selectedNqCardTf = optionalInterval;
  } else if (!isNqSymbol(partA) || isRatioMode) {
    chartInterval = '1d';
  }
  syncRatioHeaderUI();
  syncNqIntervalToolbarUI();
  loadChart();
}

function toggleRatioMode() {
  isRatioMode = !isRatioMode;
  if (isRatioMode && !partB) {
    partB = (partA === 'SPY') ? 'QQQ' : 'SPY';
  }
  syncRatioHeaderUI();
  syncNqIntervalToolbarUI();
  loadChart();
}

function swapRatioParts() {
  if (!isRatioMode || !partB) return;
  const tmp = partA;
  partA = partB;
  partB = tmp;
  syncRatioHeaderUI();
  loadChart();
}

function setQuickRatio(benchSym) {
  if (!benchSym) {
    isRatioMode = false;
    partB = '';
  } else {
    isRatioMode = true;
    partB = benchSym;
  }
  syncRatioHeaderUI();
  syncNqIntervalToolbarUI();
  loadChart();
}

function setQuickRatioSector() {
  if (!currentChartData || !currentChartData.performance_a) return;
  const sec = currentChartData.performance_a.sector;
  if (!sec || sec === 'Unknown' || sec === 'Index / Composite') {
    alert('No specific Sector linked to this asset.');
    return;
  }
  isRatioMode = true;
  partB = `SECTOR:${sec}`;
  syncRatioHeaderUI();
  loadChart();
}

function setQuickRatioTheme() {
  if (!currentChartData || !currentChartData.performance_a) return;
  const thm = currentChartData.performance_a.theme;
  if (!thm || thm === 'General') {
    alert('No specific Theme linked to this asset.');
    return;
  }
  isRatioMode = true;
  partB = `THEME:${thm}`;
  syncRatioHeaderUI();
  loadChart();
}

function syncRatioHeaderUI() {
  const btn = document.getElementById('btn_toggle_ratio');
  const wrap = document.getElementById('ratio_controls_wrap');
  btn.classList.toggle('active', isRatioMode);
  wrap.style.display = isRatioMode ? 'flex' : 'none';

  document.querySelectorAll('.ratio-chip').forEach(c => c.classList.remove('active'));
  if (!isRatioMode) {
    document.getElementById('qchip_off')?.classList.add('active');
  } else if (partB.startsWith('SECTOR:')) {
    document.getElementById('qchip_SECTOR')?.classList.add('active');
  } else if (partB.startsWith('THEME:')) {
    document.getElementById('qchip_THEME')?.classList.add('active');
  } else {
    document.getElementById(`qchip_${partB}`)?.classList.add('active');
  }
}

// ============================================================================
// Chart Engine & Rendering
// ============================================================================
function initChartEngine() {
  const container = document.getElementById('chart_tv');
  const stage = container.parentElement;
  chart = LightweightCharts.createChart(container, {
    width: stage.clientWidth || container.clientWidth,
    height: stage.clientHeight || container.clientHeight,
    layout: {
      background: { type: 'solid', color: '#080b11' },
      textColor: '#94a3b8',
      fontSize: 11,
    },
    grid: {
      vertLines: { color: '#111827' },
      horzLines: { color: '#111827' },
    },
    crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
    rightPriceScale: {
      borderColor: '#1e293b',
      scaleMargins: { top: 0.08, bottom: 0.24 },
    },
    timeScale: {
      visible: true,
      timeVisible: false,
      secondsVisible: false,
      borderColor: '#1e293b',
      rightOffset: 14,
      barSpacing: 7,
      minBarSpacing: 0.15,
    },
  });

  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981',
    downColor: '#ef4444',
    borderUpColor: '#10b981',
    borderDownColor: '#ef4444',
    wickUpColor: '#10b981',
    wickDownColor: '#ef4444',
    autoscaleInfoProvider: (baseImpl) => {
      const base = baseImpl ? baseImpl() : null;
      const bars = (currentChartData && currentChartData.bars) || [];
      if (!bars.length) return base;
      const recent = bars.slice(-90);
      let rMin = Infinity, rMax = -Infinity;
      for (let i = 0; i < recent.length; i++) {
        if (recent[i].low < rMin) rMin = recent[i].low;
        if (recent[i].high > rMax) rMax = recent[i].high;
      }
      if (!isFinite(rMin) || !isFinite(rMax)) return base;
      if (!base || !base.priceRange) {
        return { priceRange: { minValue: rMin, maxValue: rMax } };
      }
      const bMin = base.priceRange.minValue;
      const bMax = base.priceRange.minValue !== undefined ? base.priceRange.maxValue : rMax;
      const bSpan = Math.max(1e-6, bMax - bMin);
      const rSpan = Math.max(1e-6, rMax - rMin);
      const latestClose = bars[bars.length - 1].close;
      // If current bars are outside range or compressed to <22% of chart height by old 2Y/5Y extremes, frame Y-axis around current bars
      if (latestClose < bMin || latestClose > bMax || (rSpan / bSpan) < 0.22) {
        const pad = rSpan * 0.12;
        return {
          priceRange: {
            minValue: Math.max(0, rMin - pad),
            maxValue: rMax + pad,
          },
        };
      }
      return base;
    },
  });

  // crosshairMarkerVisible: false removes the hover circles on all indicator lines
  // autoscaleInfoProvider: () => null ensures the Y-axis scales strictly to visible price bars rather than distant lagging MAs
  const noAutoScale = () => null;
  ema8Series = chart.addLineSeries({ color: '#a855f7', lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, visible: false, autoscaleInfoProvider: noAutoScale });
  ema10Series = chart.addLineSeries({ color: '#38bdf8', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: noAutoScale });
  ema20Series = chart.addLineSeries({ color: '#f59e0b', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: noAutoScale });
  ema21Series = chart.addLineSeries({ color: '#22d3ee', lineWidth: 1.5, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, visible: false, autoscaleInfoProvider: noAutoScale });
  sma50Series = chart.addLineSeries({ color: '#10b981', lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: noAutoScale });
  sma200Series = chart.addLineSeries({ color: '#ef4444', lineWidth: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: noAutoScale });

  larssonFastSeries = chart.addLineSeries({ color: 'rgba(234,179,8,0.85)', lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: noAutoScale });
  larssonSlowSeries = chart.addLineSeries({ color: 'rgba(56,189,248,0.85)', lineWidth: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false, autoscaleInfoProvider: noAutoScale });

  rsLineSeries = chart.addLineSeries({
    color: '#ec4899',
    lineWidth: 1.5,
    priceScaleId: 'rs_scale',
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  });
  rsMaSeries = chart.addLineSeries({
    color: 'rgba(236,72,153,0.45)',
    lineWidth: 1,
    lineStyle: 2,
    priceScaleId: 'rs_scale',
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  });
  chart.priceScale('rs_scale').applyOptions({
    scaleMargins: { top: 0.62, bottom: 0.25 },
    visible: false,
  });

  volumeSeries = chart.addHistogramSeries({
    priceFormat: { type: 'volume' },
    priceScaleId: 'vol_scale',
    priceLineVisible: false,
    lastValueVisible: false,
  });
  volMa20Series = chart.addLineSeries({
    color: '#fbbf24',
    lineWidth: 1,
    priceScaleId: 'vol_scale',
    priceLineVisible: false,
    lastValueVisible: false,
    crosshairMarkerVisible: false,
  });
  chart.priceScale('vol_scale').applyOptions({
    scaleMargins: { top: 0.79, bottom: 0.0 },
  });

  chart.timeScale().subscribeVisibleTimeRangeChange(() => {
    scheduleLarssonRender();
    renderAllDrawings();
  });
  chart.timeScale().subscribeVisibleLogicalRangeChange(() => {
    applyMarkerTextVisibility(false);
  });

  chart.subscribeCrosshairMove(param => {
    const leg = document.getElementById('ohlc_legend');
    const hdrClimax = document.getElementById('hdr_climax_badge');
    const stageHoverBadge = document.getElementById('stage_ml_hover_badge');
    if (!param || !param.time || !param.seriesData) {
      if (stageHoverBadge) stageHoverBadge.style.display = 'none';
      // Restore header climax badge to latest bar when cursor leaves
      if (hdrClimax && currentChartData && currentChartData.exhaustion && currentChartData.exhaustion.current_prob_pct !== undefined) {
        const exh = currentChartData.exhaustion;
        const pc = exh.pivots_current || {};
        const p5 = exh.pivots_5d_peak || {};
        const reg = exh.regime === 'downtrend' ? 'DT' : 'UT';
        const hiP = reg === 'UT' ? (pc.ut_high || 0) : (pc.dt_high || 0);
        const loP = reg === 'UT' ? (pc.ut_low || 0) : (pc.dt_low || 0);
        const max5 = Math.max(p5.ut_high || 0, p5.ut_low || 0, p5.dt_high || 0, p5.dt_low || 0);
        const colorHex = max5 >= 50 ? (exh.status === 'climax' ? '#f43f5e' : '#38bdf8') : (max5 >= 40 ? '#f59e0b' : '#10b981');
        const bgRgba = max5 >= 50 ? 'rgba(56,189,248,0.18)' : (max5 >= 40 ? 'rgba(245,158,11,0.18)' : 'rgba(16,185,129,0.15)');
        hdrClimax.style.background = bgRgba;
        hdrClimax.style.color = colorHex;
        hdrClimax.style.border = `1px solid ${colorHex}`;
        hdrClimax.textContent = `🤖 High: ${hiP.toFixed(0)}% | Low: ${loP.toFixed(0)}%`;
      }
      return;
    }
    const b = param.seriesData.get(candleSeries);
    if (!b) return;

    // Show hovered bar's 4-Model Pivot probabilities and predicted MAE/MFE in header badge and canvas stage badge (no date)
    if (currentChartData && currentChartData.exhaustion && currentChartData.exhaustion._byDate) {
      const pt = currentChartData.exhaustion._byDate[param.time];
      if (pt) {
        const reg = pt.regime || 'UT';
        const hiP = reg === 'UT' ? (pt.ut_high || 0) : (pt.dt_high || 0);
        const loP = reg === 'UT' ? (pt.ut_low || 0) : (pt.dt_low || 0);
        const mt = Number(pt.maj_ut_top || 0);
        const mb = Number(pt.maj_dt_low || 0);
        let majTag = '';
        if (mt >= 35 || mb >= 35) {
          majTag = mt >= mb ? ` · Top: ${mt.toFixed(0)}%` : ` · Bot: ${mb.toFixed(0)}%`;
        }

        let mfeAtr = 0;
        let maeAtr = 0;
        let mfePts = null;
        let maePts = null;
        let dirLabel = '';
        if (hiP >= loP) {
          mfeAtr = Number(pt.mfe_hi !== undefined ? pt.mfe_hi : (pt.mfe || 0));
          maeAtr = Number(pt.mae_hi !== undefined ? pt.mae_hi : (pt.mae || 0));
          mfePts = pt.mfe_hi_pts !== undefined ? pt.mfe_hi_pts : pt.mfe_pts;
          maePts = pt.mae_hi_pts !== undefined ? pt.mae_hi_pts : pt.mae_pts;
          dirLabel = 'SHORT';
        } else {
          mfeAtr = Number(pt.mfe_lo !== undefined ? pt.mfe_lo : (pt.mfe || 0));
          maeAtr = Number(pt.mae_lo !== undefined ? pt.mae_lo : (pt.mae || 0));
          mfePts = pt.mfe_lo_pts !== undefined ? pt.mfe_lo_pts : pt.mfe_pts;
          maePts = pt.mae_lo_pts !== undefined ? pt.mae_lo_pts : pt.mae_pts;
          dirLabel = 'LONG';
        }

        let excTagStage = '';
        let excTagHdr = '';
        if (mfeAtr > 0 || (mfePts !== null && mfePts !== undefined && Number(mfePts) > 0)) {
          if (mfePts !== null && mfePts !== undefined && Number(mfePts) > 0) {
            const ptsSign = Number(mfePts) >= 0 ? '+' : '';
            excTagStage = ` | [${dirLabel}] MFE: ${ptsSign}${Number(mfePts).toFixed(1)} pt (${mfeAtr.toFixed(2)} ATR) · MAE: -${Number(maePts || 0).toFixed(1)} pt (${maeAtr.toFixed(2)} ATR)`;
            excTagHdr = ` | MFE: ${mfeAtr.toFixed(1)}x (${ptsSign}${Number(mfePts).toFixed(0)}p) · MAE: ${maeAtr.toFixed(1)}x`;
          } else {
            excTagStage = ` | [${dirLabel}] MFE: ${mfeAtr.toFixed(2)} ATR · MAE: ${maeAtr.toFixed(2)} ATR`;
            excTagHdr = ` | MFE: ${mfeAtr.toFixed(1)}x · MAE: ${maeAtr.toFixed(1)}x`;
          }
        }

        const maxBar = Math.max(hiP, loP, mt, mb);
        const colorHex = maxBar >= 50 ? (hiP >= loP ? '#f43f5e' : '#38bdf8') : (maxBar >= 40 ? '#f59e0b' : '#10b981');
        const bgRgba = maxBar >= 50 ? 'rgba(56,189,248,0.18)' : (maxBar >= 40 ? 'rgba(245,158,11,0.18)' : 'rgba(16,185,129,0.15)');
        const txtHdr = `🤖 High: ${hiP.toFixed(1)}% | Low: ${loP.toFixed(1)}%${majTag}${excTagHdr}`;
        const txtStage = `🤖 High: ${hiP.toFixed(1)}% | Low: ${loP.toFixed(1)}%${majTag}${excTagStage}`;
        if (hdrClimax) {
          hdrClimax.style.background = bgRgba;
          hdrClimax.style.color = colorHex;
          hdrClimax.style.border = `1px solid ${colorHex}`;
          hdrClimax.textContent = txtHdr;
        }
        if (stageHoverBadge) {
          stageHoverBadge.style.display = 'block';
          stageHoverBadge.style.background = bgRgba;
          stageHoverBadge.style.color = colorHex;
          stageHoverBadge.style.borderColor = colorHex;
          stageHoverBadge.textContent = txtStage;
        }
      }
    }
  });

  const syncStageDimensions = () => {
    const w = stage.clientWidth;
    const h = stage.clientHeight;
    if (w > 0 && h > 0) {
      chart.applyOptions({ width: w, height: h });
      resizeCanvas();
      scheduleLarssonRender();
    }
  };

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(syncStageDimensions).observe(stage);
  }
  window.addEventListener('resize', syncStageDimensions);
  setTimeout(syncStageDimensions, 30);

  initDrawingEvents();
  resizeCanvas();
}

function fitYAxisToVisibleBars(bars) {
  if (!chart || !candleSeries) return;
  const nBars = Array.isArray(bars) ? bars.length : 0;
  chart.timeScale().fitContent();
  if (nBars > 0) {
    try {
      chart.timeScale().setVisibleLogicalRange({ from: 0, to: Math.max(10, nBars - 1) + 6 });
    } catch (e) {}
  }

  // Always reset Y-axis autoScale to true (toggle false -> true) so switching tickers immediately scales to the new ticker's visible bars
  chart.priceScale('right').applyOptions({ autoScale: false });
  chart.priceScale('right').applyOptions({
    autoScale: true,
    scaleMargins: { top: 0.08, bottom: 0.24 },
  });
  chart.priceScale('rs_scale').applyOptions({ autoScale: true });
  chart.priceScale('vol_scale').applyOptions({ autoScale: true });

  requestAnimationFrame(() => {
    if (!chart) return;
    chart.timeScale().fitContent();
    if (nBars > 0) {
      try {
        chart.timeScale().setVisibleLogicalRange({ from: 0, to: Math.max(10, nBars - 1) + 6 });
      } catch (e) {}
    }
    chart.priceScale('right').applyOptions({ autoScale: false });
    chart.priceScale('right').applyOptions({ autoScale: true });
    scheduleLarssonRender();
    renderAllDrawings();
    applyMarkerTextVisibility(true);
  });
}

let lastLoadedSymbol = '';
let lastLoadedIsRatio = false;
let lastLoadedPartB = '';
let lastLoadedInterval = '';
let lastLoadedHistoryWindow = '2y';
let lastLoadedChartKey = '';

async function loadChart(forceFullTimeFit = false, preserveViewport = false) {
  syncNqIntervalToolbarUI();
  let modelVer = document.getElementById('cfg_pivot_model_ver')?.value || 'v3';
  if (!isRatioMode && isNqSymbol(partA) && futuresModelMode === 'wickless' && modelVer !== 'trendlab') {
    modelVer = 'wickless';
  }
  const activeKey = `${partA}|${isRatioMode ? partB : ''}|${historyWindow}|${chartInterval}|${modelVer}`;

  const isSameAssetAndInterval = chart &&
    (lastLoadedSymbol === partA) &&
    (lastLoadedIsRatio === isRatioMode) &&
    (lastLoadedPartB === (isRatioMode ? partB : '')) &&
    (lastLoadedInterval === chartInterval) &&
    (lastLoadedHistoryWindow === historyWindow);

  const prevBarsLen = (currentChartData && currentChartData.bars) ? currentChartData.bars.length : 0;
  let savedLogicalRange = null;
  if (!forceFullTimeFit && chart && prevBarsLen > 0) {
    try {
      const lr = chart.timeScale().getVisibleLogicalRange();
      if (lr && Number.isFinite(lr.from) && Number.isFinite(lr.to) && lr.to > lr.from) {
        savedLogicalRange = lr;
      }
    } catch (e) {
      savedLogicalRange = null;
    }
  }

  const larssonSpan = document.getElementById('cfg_larsson_span').value || '32';
  const emaSpans = getConfiguredEmaSpans().join(',');
  const smaSpans = getConfiguredSmaSpans().join(',');
  const compareParam = (isRatioMode && partB) ? `&compare=${encodeURIComponent(partB)}` : '';
  const intervalParam = (!isRatioMode && isNqSymbol(partA) && chartInterval !== '1d') ? `&interval=${encodeURIComponent(chartInterval)}` : '';
  const url = `/api/chart?symbol=${encodeURIComponent(partA)}${compareParam}&history=${historyWindow}${intervalParam}&larsson_fastest=${larssonSpan}&ema_spans=${emaSpans}&sma_spans=${smaSpans}&model_ver=${encodeURIComponent(modelVer)}`;

  const res = await fetch(url);
  const data = await res.json();
  if (data.error) {
    alert(data.error);
    return;
  }
  if (data.exhaustion && Array.isArray(data.exhaustion.series)) {
    const map = {};
    data.exhaustion.series.forEach(s => { map[s.time] = s; });
    data.exhaustion._byDate = map;
  }
  currentChartData = data;
  lastLoadedSymbol = partA;
  lastLoadedIsRatio = isRatioMode;
  lastLoadedPartB = isRatioMode ? partB : '';
  lastLoadedInterval = chartInterval;
  lastLoadedHistoryWindow = historyWindow;
  lastLoadedChartKey = activeKey;

  if (chart) {
    chart.timeScale().applyOptions({
      timeVisible: !!data.is_intraday,
      secondsVisible: false,
      minBarSpacing: 0.15,
    });
  }

  // Update Header Pills
  const pa = data.part_a || {};
  document.getElementById('pill_a_type').textContent = (pa.type || 'ASSET').toUpperCase();
  document.getElementById('pill_a_sym').textContent = pa.type === 'sector' || pa.type === 'theme' ? pa.key : pa.id;
  document.getElementById('pill_a_name').textContent = pa.name || '';

  if (data.is_ratio && data.part_b) {
    const pb = data.part_b;
    document.getElementById('pill_b_type').textContent = (pb.type || 'ASSET').toUpperCase();
    document.getElementById('pill_b_sym').textContent = pb.type === 'sector' || pb.type === 'theme' ? pb.key : pb.id;
    document.getElementById('pill_b_name').textContent = pb.name || '';
  }

  // Update Chart Title Bar
  const asset = data.asset || {};
  const hdrType = document.getElementById('hdr_asset_type');
  hdrType.textContent = (asset.type || 'stock').toUpperCase();
  hdrType.className = `type-tag type-${asset.type || 'stock'}`;
  document.getElementById('hdr_asset_sym').textContent = asset.key || asset.id;
  document.getElementById('hdr_asset_name').textContent = asset.name || '';

  const hdrAtr = document.getElementById('hdr_ticker_atr_badge');
  const pf = data.performance || {};
  if (hdrAtr) {
    if (pf.adr_pct) {
      hdrAtr.style.display = 'inline-block';
      const extStr = pf.ext_sma50_adr != null ? ` · ${pf.ext_sma50_adr >= 0 ? '+' : ''}${pf.ext_sma50_adr.toFixed(1)}x 50MA` : '';
      hdrAtr.textContent = `ATR: ${pf.adr_pct.toFixed(1)}%${extStr}`;
      hdrAtr.title = `Daily 20-Day ATR: ${pf.adr_pct.toFixed(2)}% | 50 SMA Distance: ${pf.ext_sma50_adr != null ? pf.ext_sma50_adr.toFixed(2) : '--'} ATR multiples`;
    } else {
      hdrAtr.style.display = 'none';
    }
  }

  if (data.larsson_spans) {
    document.getElementById('lbl_larsson_spans').textContent = `(${data.larsson_spans.join(', ')})`;
  }

  // Clear markers and price lines
  try {
    candleSeries.setMarkers([]);
    clearNqTradePlanLinesOnChart();
  } catch (e) {}

  // Feed Series
  candleSeries.setData(data.bars || []);
  volumeSeries.setData(data.volume || []);
  volMa20Series.setData(data.vol_ma20 || []);
  const emas = data.emas || [data.ema8 || [], data.ema10 || [], data.ema20 || [], data.ema21 || []];
  const smas = data.smas || [data.sma50 || [], data.sma200 || []];
  ema8Series.setData(emas[0] || []);
  ema10Series.setData(emas[1] || []);
  ema20Series.setData(emas[2] || []);
  ema21Series.setData(emas[3] || []);
  sma50Series.setData(smas[0] || []);
  sma200Series.setData(smas[1] || []);

  const lFast = (data.larsson || []).filter(d => d.fast !== null).map(d => ({ time: d.time, value: d.fast }));
  const lSlow = (data.larsson || []).filter(d => d.slow !== null).map(d => ({ time: d.time, value: d.slow }));
  larssonFastSeries.setData(lFast);
  larssonSlowSeries.setData(lSlow);

  const rsPoints = (data.rs_line || []).map(d => ({ time: d.time, value: d.value }));
  const rsMaPoints = (data.rs_line || []).map(d => ({ time: d.time, value: d.ma }));
  rsLineSeries.setData(rsPoints);
  rsMaSeries.setData(rsMaPoints);

  updateIndicatorVisibility();
  renderEPMarkers();
  const newBarsLen = (data.bars || []).length;
  const WL_MIN_RIGHT = 14;
  if (!forceFullTimeFit && savedLogicalRange && newBarsLen > 0) {
    const span = savedLogicalRange.to - savedLogicalRange.from;
    const offsetFromRight = (prevBarsLen - 1) - savedLogicalRange.to;
    const adjOffset = (offsetFromRight <= 2) ? Math.min(offsetFromRight, -WL_MIN_RIGHT) : offsetFromRight;
    const newTo = (newBarsLen - 1) - offsetFromRight + (offsetFromRight - adjOffset);
    const newFrom = newTo - span;
    requestAnimationFrame(() => {
      if (!chart) return;
      try {
        chart.timeScale().setVisibleLogicalRange({ from: newFrom, to: newTo });
      } catch (e) {}
      try {
        chart.priceScale('right').applyOptions({ autoScale: false });
        chart.priceScale('right').applyOptions({
          autoScale: true,
          scaleMargins: { top: 0.08, bottom: 0.24 },
        });
      } catch (e) {}
      scheduleLarssonRender();
      renderAllDrawings();
      applyMarkerTextVisibility(true);
    });
  } else {
    fitYAxisToVisibleBars(data.bars || [], forceFullTimeFit);
  }
  setTimeout(scheduleLarssonRender, 40);

  // Update Info Panel & Annotations
  renderInfoPanel(data);
  syncWatchlistItemNotesUI();
  renderWatchlistItems();
  updateHeaderDevelopingBarBadge();
  loadAnnotations(getActiveChartIdentifier());
}

function reloadChart() {
  persistChartSettings();
  loadChart(false);
}

function setHistoryWindow(win) {
  historyWindow = win;
  ['3m', '6m', '1y', '2y', '5y', '10y', 'full'].forEach(w => {
    document.getElementById(`tf_${w}`)?.classList.toggle('active', (w === win || (w === 'full' && (win === 'max' || win === 'all'))));
  });
  persistChartSettings();
  loadChart(true);
}

function resetChartZoom() {
  if (chart) {
    fitYAxisToVisibleBars((currentChartData && currentChartData.bars) || [], true);
  }
  scheduleLarssonRender();
}

function resolvePivotTriggerPrice(ce, thr) {
  const byThr = ce.trigger_prices_by_thr || {};
  const exactKey = String(Math.round(thr));
  if (byThr[exactKey] !== undefined) return Number(byThr[exactKey]);
  const loStep = Math.floor(thr / 5) * 5;
  const hiStep = Math.ceil(thr / 5) * 5;
  const pLo = byThr[String(loStep)];
  const pHi = byThr[String(hiStep)];
  if (pLo !== undefined && pHi !== undefined && hiStep > loStep) {
    const frac = (thr - loStep) / (hiStep - loStep);
    return Number(pLo) + frac * (Number(pHi) - Number(pLo));
  }
  const nearKey = String(Math.round(thr / 5) * 5);
  if (byThr[nearKey] !== undefined) return Number(byThr[nearKey]);
  return ce.intrabar_trigger_price !== undefined ? Number(ce.intrabar_trigger_price) : NaN;
}

function fmtPivotIntrabarSuffix(ce, thr, showIntrabar) {
  if (!showIntrabar) return '';
  const isHi = ce.type === 'ut_high' || ce.type === 'dt_high' || ce.type === 'maj_ut_top' || ce.is_high_pivot;
  const isWl = !!ce.is_wickless;

  let timeBadge = '';
  if (ce.time_badge) {
    timeBadge = ce.time_badge;
  } else if (isWl) {
    timeBadge = ce.touch_time || 'Touch';
  } else {
    timeBadge = ce.earliest_time || (ce.trade_plan && ce.trade_plan.time_badge) || '';
  }
  if (!timeBadge && ce.trade_plan && ce.trade_plan.bar_time) {
    timeBadge = (ce.trade_plan.bar_time || '').replace(/^\d{4}-/, '').trim();
  }

  let detectP = NaN;
  if (isWl) {
    detectP = (ce.touch_trigger_price !== undefined && ce.touch_trigger_price !== null)
      ? Number(ce.touch_trigger_price)
      : (ce.touch_price !== undefined ? Number(ce.touch_price) : (isHi ? Number(ce.high) : Number(ce.low)));
  } else {
    if (ce.earliest_price !== undefined && ce.earliest_price !== null && !isNaN(Number(ce.earliest_price))) {
      detectP = Number(ce.earliest_price);
    } else if (ce.trade_plan && ce.trade_plan.entry_px && !isNaN(Number(ce.trade_plan.entry_px))) {
      detectP = Number(ce.trade_plan.entry_px);
    } else {
      detectP = resolvePivotTriggerPrice(ce, thr);
    }
  }

  if (isNaN(detectP) || detectP <= 0) return '';

  const extP = (ce.extreme_price !== undefined && ce.extreme_price !== null && !isNaN(Number(ce.extreme_price)))
    ? Number(ce.extreme_price)
    : (isHi ? Number(ce.high) : Number(ce.low));

  const isFutures = Math.abs(detectP) >= 1000;
  const dec = isFutures ? (detectP % 1 === 0 ? 0 : 2) : (Math.abs(detectP) < 10 ? 3 : 2);
  const pStr = detectP.toFixed(dec);
  const extDiff = !isNaN(extP) ? Math.abs(extP - detectP) : 0;
  const extStr = extDiff > (isFutures ? 0.5 : 0.05)
    ? ` (${isHi ? 'Hi' : 'Lo'} ${isFutures ? '' : '$'}${extP.toFixed(dec)})`
    : '';
  const tStr = timeBadge ? ` [${timeBadge}]` : '';
  return `${tStr} @${isFutures ? '' : '$'}${pStr}${extStr}`;
}

function updateIntrabarTriggerRow(exh) {
  const trigRowEl = document.getElementById('exh_intrabar_trig_row');
  if (!trigRowEl || !exh) return;
  const thrMap = getEffectivePivotThresholds(exh);
  const allEvs = [
    ...(exh.ut_high_events || []),
    ...(exh.ut_low_events || []),
    ...(exh.dt_high_events || []),
    ...(exh.dt_low_events || []),
    ...(exh.maj_ut_top_events || []),
    ...(exh.maj_dt_low_events || []),
    ...(exh.hl_floor_events || []),
    ...(exh.ll_ceiling_events || []),
  ].filter(e => {
    const mThr = thrMap[e.type] !== undefined ? thrMap[e.type] : 50;
    return e.prob_pct >= mThr;
  }).sort((a, b) => compareChartTime(a.date, b.date));
  if (allEvs.length > 0) {
    const lastEv = allEvs[allEvs.length - 1];
    const isHi = lastEv.type === 'ut_high' || lastEv.type === 'dt_high' || lastEv.type === 'maj_ut_top' || lastEv.type === 'll_ceiling' || lastEv.is_high_pivot;
    const isWl = !!lastEv.is_wickless;
    const mThr = thrMap[lastEv.type] !== undefined ? thrMap[lastEv.type] : 50;
    let detectP = NaN;
    if (isWl) {
      detectP = (lastEv.touch_trigger_price !== undefined && lastEv.touch_trigger_price !== null)
        ? Number(lastEv.touch_trigger_price)
        : (lastEv.touch_price !== undefined ? Number(lastEv.touch_price) : (isHi ? Number(lastEv.high) : Number(lastEv.low)));
    } else {
      if (lastEv.earliest_price !== undefined && lastEv.earliest_price !== null && !isNaN(Number(lastEv.earliest_price))) {
        detectP = Number(lastEv.earliest_price);
      } else {
        detectP = resolvePivotTriggerPrice(lastEv, mThr);
      }
    }
    const extP = (lastEv.extreme_price !== undefined && lastEv.extreme_price !== null && !isNaN(Number(lastEv.extreme_price)))
      ? Number(lastEv.extreme_price)
      : (isHi ? Number(lastEv.high) : Number(lastEv.low));
    const isFutures = Math.abs(detectP) >= 1000;
    const dec = isFutures ? (detectP % 1 === 0 ? 0 : 2) : (Math.abs(detectP) < 10 ? 3 : 2);
    const lblMap = {
      ut_high: 'UT High',
      ut_low: 'UT Low',
      dt_high: 'DT High',
      dt_low: 'DT Low',
      maj_ut_top: '👑 Major Top',
      maj_dt_low: '🚀 Major Bottom',
      hl_floor: '🛡️ HL Floor',
      ll_ceiling: '🧱 LL Ceiling',
    };
    const dtStr = lastEv.date_str || fmtChartTimeLabel(lastEv.date);
    const tBadge = lastEv.time_badge || lastEv.earliest_time || '';
    const tBadgeStr = tBadge ? ` [${tBadge}]` : '';
    const extDiff = !isNaN(extP) ? Math.abs(extP - detectP) : 0;
    const extStr = extDiff > (isFutures ? 0.5 : 0.05)
      ? ` (${isHi ? 'Hi' : 'Lo'} ${isFutures ? '' : '$'}${Number(extP).toFixed(dec)})`
      : '';
    trigRowEl.textContent = `${dtStr}${tBadgeStr} ${lblMap[lastEv.type] || lastEv.type} (≥${Math.round(mThr)}%): @${isFutures ? '' : '$'}${Number(detectP).toFixed(dec)}${extStr}`;
  } else {
    trigRowEl.textContent = 'None in view';
  }
}

function clearNqTradePlanLinesOnChart() {
  if (!candleSeries || !Array.isArray(nqTradePlanPriceLines)) return;
  nqTradePlanPriceLines.forEach(line => {
    try {
      candleSeries.removePriceLine(line);
    } catch (e) {}
  });
  nqTradePlanPriceLines = [];
}

function renderNqTradePlanLinesOnChart(plan, showLines = true) {
  clearNqTradePlanLinesOnChart();
  // Simulated entries, stoplosses, targets markings removed from charts per requirements
}

let _rawChartMarkers = [];
let _markersTextVisible = null;
const PIVOT_TEXT_ZOOM_THRESHOLD = 70; // Show text when visible candles <= 70, hide text when > 70 candles

function getVisibleCandlesCount() {
  if (!chart) return 999;
  try {
    const range = chart.timeScale().getVisibleLogicalRange();
    if (range && Number.isFinite(range.from) && Number.isFinite(range.to)) {
      const count = range.to - range.from;
      if (count > 0) return count;
    }
  } catch (e) {}
  if (currentChartData && Array.isArray(currentChartData.bars)) {
    return currentChartData.bars.length;
  }
  return 999;
}

function applyMarkerTextVisibility(force = false) {
  if (!candleSeries) return;
  if (!_rawChartMarkers || !_rawChartMarkers.length) {
    if (_markersTextVisible !== null) {
      candleSeries.setMarkers([]);
      _markersTextVisible = null;
    }
    return;
  }
  const autoHide = document.getElementById('cfg_pivot_zoom_text')?.checked ?? true;
  const visibleCandles = getVisibleCandlesCount();
  const shouldShowText = !autoHide || (visibleCandles <= PIVOT_TEXT_ZOOM_THRESHOLD);

  if (!force && _markersTextVisible === shouldShowText) {
    return; // State unchanged, debounces zoom/pan events
  }
  _markersTextVisible = shouldShowText;

  const markers = _rawChartMarkers.map(m => {
    if (m.isPivot) {
      return {
        time: m.time,
        position: m.position,
        color: m.color,
        shape: m.shape,
        text: shouldShowText ? (m.fullText || m.text || '') : '',
      };
    }
    return {
      time: m.time,
      position: m.position,
      color: m.color,
      shape: m.shape,
      text: m.fullText || m.text || '',
    };
  });

  candleSeries.setMarkers(markers);
}

function onPivotZoomTextToggle() {
  persistChartSettings();
  applyMarkerTextVisibility(true);
}

function renderEPMarkers() {
  if (!candleSeries || !currentChartData) return;
  const showEP = document.getElementById('cfg_ep_markers').checked;
  const showPivotHighs = document.getElementById('cfg_climax_markers')?.checked;
  const showPivotLows = document.getElementById('cfg_pivot_low_markers')?.checked;
  const showMajorRev = document.getElementById('cfg_major_rev_markers')?.checked ?? true;
  const showHlFloor = document.getElementById('cfg_hl_floor_markers')?.checked ?? true;
  const showLlCeiling = document.getElementById('cfg_ll_ceiling_markers')?.checked ?? true;
  const showIntrabarPrice = document.getElementById('cfg_pivot_intrabar_price')?.checked ?? true;
  try {
    localStorage.setItem('ep_wl_pivot_intrabar', showIntrabarPrice ? '1' : '0');
  } catch (e) {}
  const eps = currentChartData.ep_events || [];
  const exh = currentChartData.exhaustion || {};
  const pf = currentChartData.performance || {};
  const thrMap = getEffectivePivotThresholds(exh, pf);
  const thrUtHigh = thrMap.ut_high ?? 55;
  const thrUtLow = thrMap.ut_low ?? 45;
  const thrDtHigh = thrMap.dt_high ?? 55;
  const thrDtLow = thrMap.dt_low ?? 50;
  const thrMajUtTop = thrMap.maj_ut_top ?? 50;
  const thrMajDtLow = thrMap.maj_dt_low ?? 50;
  const thrHlFloor = thrMap.hl_floor ?? 55;
  const thrLlCeiling = thrMap.ll_ceiling ?? 55;

  const utHighEvents = (exh.ut_high_events || exh.climax_events || []).filter(ce => ce.prob_pct >= thrUtHigh);
  const utLowEvents = (exh.ut_low_events || []).filter(ce => ce.prob_pct >= thrUtLow);
  const dtHighEvents = (exh.dt_high_events || []).filter(ce => ce.prob_pct >= thrDtHigh);
  const dtLowEvents = (exh.dt_low_events || []).filter(ce => ce.prob_pct >= thrDtLow);
  const majUtTopEvents = (exh.maj_ut_top_events || []).filter(ce => ce.prob_pct >= thrMajUtTop);
  const majDtLowEvents = (exh.maj_dt_low_events || []).filter(ce => ce.prob_pct >= thrMajDtLow);
  const hlFloorEvents = (exh.hl_floor_events || []).filter(ce => ce.prob_pct >= thrHlFloor);
  const llCeilingEvents = (exh.ll_ceiling_events || []).filter(ce => ce.prob_pct >= thrLlCeiling);
  const badge = document.getElementById('hdr_ep_count_badge');

  if (eps.length > 0) {
    badge.style.display = 'inline-block';
    badge.textContent = `⚡ ${eps.length} Strong EP${eps.length > 1 ? 's' : ''}`;
  } else {
    badge.style.display = 'none';
  }

  const allMarkers = [];

  if (showEP && eps.length) {
    const byDate = {};
    eps.forEach(ep => {
      if (!byDate[ep.date]) byDate[ep.date] = [];
      byDate[ep.date].push(ep);
    });

    Object.keys(byDate).sort().forEach(dt => {
      const list = byDate[dt];
      const top = list[0];
      if (top.is_group_event) {
        const lbl = list.length > 1
          ? `⚡ ${list.length} Group EPs (${top.symbol} +${top.gap_pct}%)`
          : `⚡ ${top.symbol} EP +${top.gap_pct}% (${top.rvol}x)`;
        allMarkers.push({
          time: dt,
          position: 'belowBar',
          color: '#38bdf8',
          shape: 'arrowUp',
          text: lbl,
          fullText: lbl,
          isPivot: false,
        });
      } else {
        const isT1 = top.tier_badge === 'Tier 1 Ultra';
        const txt = `${isT1 ? '🔥 T1 EP' : '⚡ EP'} +${top.gap_pct}% (${top.rvol}x)`;
        allMarkers.push({
          time: dt,
          position: 'belowBar',
          color: isT1 ? '#f59e0b' : (top.is_strong ? '#10b981' : '#38bdf8'),
          shape: 'arrowUp',
          text: txt,
          fullText: txt,
          isPivot: false,
        });
      }
    });
  }

  // 1. Uptrend Pivot Highs (🔥 UT High) & 3. Downtrend Pivot Highs (🔻 DT High)
  if (showPivotHighs) {
    const isTrendlab = (document.getElementById('cfg_pivot_model_ver')?.value === 'trendlab') || (exh.model_ver === 'trendlab');
    utHighEvents.forEach(ce => {
      const isExtreme = ce.prob_pct >= 65.0;
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrUtHigh, showIntrabarPrice);
      const pivName = currentChartData.is_intraday ? (ce.is_wickless ? 'WL High' : (isTrendlab ? 'TL High' : 'Piv High')) : (isTrendlab ? 'TL High' : 'UT High');
      const icon = isTrendlab ? '🎯 ' : (ce.is_wickless ? '⚡ ' : '🔥 ');
      const txt = `${icon}${pivName} ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'aboveBar',
        color: isExtreme ? '#f43f5e' : (isTrendlab ? '#f97316' : '#fb923c'),
        shape: 'arrowDown',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
    dtHighEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrDtHigh, showIntrabarPrice);
      const pivName = isTrendlab ? 'TL Bear-High' : 'DT High';
      const icon = isTrendlab ? '🎯 ' : '🔻 ';
      const txt = `${icon}${pivName} ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'aboveBar',
        color: '#c084fc',
        shape: 'arrowDown',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
  }

  // 2. Uptrend Pivot Lows (💎 UT Low) & 4. Downtrend Pivot Lows (🟢 DT Low)
  if (showPivotLows) {
    const isTrendlab = (document.getElementById('cfg_pivot_model_ver')?.value === 'trendlab') || (exh.model_ver === 'trendlab');
    utLowEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrUtLow, showIntrabarPrice);
      const pivName = currentChartData.is_intraday ? (ce.is_wickless ? 'WL Low' : (isTrendlab ? 'TL Low' : 'Piv Low')) : (isTrendlab ? 'TL Low' : 'UT Low');
      const icon = isTrendlab ? '🎯 ' : (ce.is_wickless ? '⚡ ' : '💎 ');
      const txt = `${icon}${pivName} ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'belowBar',
        color: isTrendlab ? '#06b6d4' : '#38bdf8',
        shape: 'arrowUp',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
    dtLowEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrDtLow, showIntrabarPrice);
      const pivName = isTrendlab ? 'TL Wash-Low' : 'DT Low';
      const icon = isTrendlab ? '🎯 ' : '🟢 ';
      const txt = `${icon}${pivName} ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'belowBar',
        color: '#22c55e',
        shape: 'arrowUp',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
  }

  // 5. Major Uptrend Reversal Tops (👑 Major Top) & 6. Major Downtrend Reversal Bottoms (🚀 Major Bottom)
  if (showMajorRev) {
    majUtTopEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrMajUtTop, showIntrabarPrice);
      const txt = `👑 Major Top ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'aboveBar',
        color: '#fbbf24',
        shape: 'arrowDown',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
    majDtLowEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrMajDtLow, showIntrabarPrice);
      const txt = `🚀 Major Bottom ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'belowBar',
        color: '#10b981',
        shape: 'arrowUp',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
  }

  // 7. Bullish Higher-Low Floors (🛡️ HL Floor)
  if (showHlFloor) {
    hlFloorEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrHlFloor, showIntrabarPrice);
      const txt = `🛡️ HL Floor ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'belowBar',
        color: '#34d399',
        shape: 'arrowUp',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
  }

  // 8. Bearish Lower-Low Ceilings (🧱 LL Ceiling)
  if (showLlCeiling) {
    llCeilingEvents.forEach(ce => {
      const trigSfx = fmtPivotIntrabarSuffix(ce, thrLlCeiling, showIntrabarPrice);
      const txt = `🧱 LL Ceiling ${ce.prob_pct.toFixed(0)}%${trigSfx}`;
      allMarkers.push({
        time: ce.date,
        position: 'aboveBar',
        color: '#f43f5e',
        shape: 'arrowDown',
        text: txt,
        fullText: txt,
        isPivot: true,
      });
    });
  }

  allMarkers.sort((a, b) => compareChartTime(a.time, b.time));
  _rawChartMarkers = allMarkers;
  applyMarkerTextVisibility(true);
  updateIntrabarTriggerRow(exh);
  checkRealtimeWicklessChartDetection(currentChartData);

  // Clear any simulated trade lines on chart
  clearNqTradePlanLinesOnChart();
  persistChartSettings();
}

// ============================================================================
// Larsson Ribbon Polygon Renderer
// ============================================================================
function scheduleLarssonRender() {
  requestAnimationFrame(drawLarssonRibbon);
}

function drawLarssonRibbon() {
  const svg = document.getElementById('larsson_ribbon_svg');
  const showL = document.getElementById('cfg_larsson').checked;
  if (!svg || !chart || !currentChartData || !showL) {
    if (svg) svg.innerHTML = '';
    return;
  }
  const lData = currentChartData.larsson || [];
  if (lData.length < 2) {
    svg.innerHTML = '';
    return;
  }
  const ts = chart.timeScale();
  const pts = [];
  for (let i = 0; i < lData.length; i++) {
    const d = lData[i];
    if (d.fast === null || d.slow === null) continue;
    const x = ts.timeToCoordinate(d.time);
    if (x === null) continue;
    const yF = larssonFastSeries.priceToCoordinate(d.fast);
    const yS = larssonSlowSeries.priceToCoordinate(d.slow);
    if (yF === null || yS === null) continue;
    pts.push({ x, yF, yS, state: d.state });
  }
  if (pts.length < 2) {
    svg.innerHTML = '';
    return;
  }
  let html = '';
  for (let i = 0; i < pts.length - 1; i++) {
    const p1 = pts[i], p2 = pts[i + 1];
    let fill = 'rgba(100,116,139,0.14)';
    if (p1.state === 'yellow') fill = 'rgba(234,179,8,0.24)';
    else if (p1.state === 'blue') fill = 'rgba(56,189,248,0.24)';
    html += `<path d="M ${p1.x} ${p1.yF} L ${p2.x} ${p2.yF} L ${p2.x} ${p2.yS} L ${p1.x} ${p1.yS} Z" fill="${fill}"/>`;
  }
  svg.innerHTML = html;
}

function updateIndicatorVisibility() {
  if (!chart) return;
  ema8Series.applyOptions({ visible: document.getElementById('cfg_ema8').checked });
  ema10Series.applyOptions({ visible: document.getElementById('cfg_ema10').checked });
  ema20Series.applyOptions({ visible: document.getElementById('cfg_ema20').checked });
  ema21Series.applyOptions({ visible: document.getElementById('cfg_ema21').checked });
  sma50Series.applyOptions({ visible: document.getElementById('cfg_sma50').checked });
  sma200Series.applyOptions({ visible: document.getElementById('cfg_sma200').checked });

  const showVol = document.getElementById('cfg_volume').checked;
  volumeSeries.applyOptions({ visible: showVol });
  volMa20Series.applyOptions({ visible: showVol });

  const showRS = document.getElementById('cfg_rs_line').checked;
  rsLineSeries.applyOptions({ visible: showRS });
  rsMaSeries.applyOptions({ visible: showRS });

  const showL = document.getElementById('cfg_larsson').checked;
  larssonFastSeries.applyOptions({ visible: showL });
  larssonSlowSeries.applyOptions({ visible: showL });
  scheduleLarssonRender();
  persistChartSettings();
}

// ============================================================================
// Right Pane: Info & Performance Panel Renderer
// ============================================================================
function fmtPct(v) {
  if (v === null || v === undefined) return '<span class="neu">--</span>';
  const cls = v > 0 ? 'pos' : (v < 0 ? 'neg' : 'neu');
  return `<span class="${cls}">${v > 0 ? '+' : ''}${v.toFixed(2)}%</span>`;
}

function selectNqCardTimeframe(tf) {
  selectedNqCardTf = tf;
  if (!isRatioMode && isNqSymbol(partA)) {
    setChartInterval(tf);
  } else if (currentChartData) {
    renderNqIntradayTradeCard(currentChartData);
  }
}

function renderNqIntradayTradeCard(data) {
  const card = document.getElementById('nq_intraday_trade_card');
  if (!card) return;
  const isGc = isGcSymbol(partA);
  const isCl = isClSymbol(partA);
  const isBtc = isBtcSymbol(partA);
  const symRoot = isGc ? 'GC' : (isCl ? 'CL' : (isBtc ? 'BTC' : 'NQ'));
  const microSym = isGc ? 'MGC' : (isCl ? 'MCL' : (isBtc ? 'MBT' : 'MNQ'));
  const fallbackKey = isGc ? 'GC=F' : (isCl ? 'CL=F' : (isBtc ? 'BTC=F' : 'NQ=F'));
  const nqInfo = (data && data.nq_intraday) ||
    (twsLiveState && twsLiveState.pivot_scores && (twsLiveState.pivot_scores[partA]?.nq_intraday || twsLiveState.pivot_scores[fallbackKey]?.nq_intraday));
  if (!nqInfo || !nqInfo.timeframes || isRatioMode || !isNqSymbol(partA)) {
    card.style.display = 'none';
    return;
  }
  card.style.display = 'flex';
  const tfs = nqInfo.timeframes || {};
  const activeTfKey = (chartInterval !== '1d' && tfs[chartInterval]) ? chartInterval : (tfs[selectedNqCardTf] ? selectedNqCardTf : '15m');
  const tfObj = tfs[activeTfKey] || tfs['15m'] || {};
  const plan = (chartInterval !== '1d' && data.active_trade_plan) ? data.active_trade_plan : (tfObj.trade_plan || nqInfo.best_trade_plan || {});
  const isWickless = (chartInterval !== '1d' && data.exhaustion && data.exhaustion.is_wickless) || (plan && plan.is_wickless) || futuresModelMode === 'wickless';

  const titleEl = document.getElementById('nq_intraday_card_title');
  if (titleEl) {
    titleEl.textContent = `⚡ ${symRoot} Intraday (5m / 15m / 1h / 4h) ML Pivot Telemetry${isWickless ? ' · ⚡ WICKLESS (TOUCH)' : ''}`;
  }

  const badge = document.getElementById('nq_intraday_active_badge');
  if (badge) {
    const isShort = plan.direction === 'SHORT' || (Number(tfObj.prob_high_pct || 0) >= Number(tfObj.prob_low_pct || 0));
    const probVal = Number(plan.prob_pct || (isShort ? tfObj.prob_high_pct : tfObj.prob_low_pct) || 0);
    const shortPlanTime = ((plan.bar_time || tfObj.last_bar_time || '').replace(/^\d{4}-/, '')).trim();
    const timeSuffix = shortPlanTime ? ` · 🕒 ${shortPlanTime}` : '';
    const wlTag = isWickless ? ' ⚡WL' : '';
    badge.textContent = `${(plan.tf || activeTfKey).toUpperCase()}${wlTag} · ${isShort ? '🔻 HIGH PIVOT' : '💎 LOW PIVOT'} ${probVal.toFixed(0)}%${timeSuffix}`;
    badge.style.background = isShort ? 'rgba(244,63,94,0.18)' : 'rgba(56,189,248,0.18)';
    badge.style.color = isShort ? '#fda4af' : '#7dd3fc';
    badge.style.border = `1px solid ${isShort ? '#f43f5e' : '#38bdf8'}`;
  }

  const stripEl = document.getElementById('nq_intraday_tf_strip');
  if (stripEl) {
    stripEl.innerHTML = ['5m', '15m', '1h', '4h'].map(tf => {
      const t = tfs[tf] || {};
      const hi = Number(t.prob_high_pct || 0);
      const lo = Number(t.prob_low_pct || 0);
      const dom = Math.max(hi, lo);
      const isHi = hi >= lo;
      const isTrig = t.status === 'pivot_high' || t.status === 'pivot_low';
      const isSel = tf === activeTfKey;
      const borderCol = isSel ? '#38bdf8' : (isTrig ? (isHi ? '#f43f5e' : '#10b981') : '#1e293b');
      const bgCol = isSel ? 'rgba(56,189,248,0.14)' : '#0b1019';
      const dirColor = isHi ? '#fb7185' : '#34d399';
      const tfBarTime = ((t.active_pivot_time || (t.trade_plan && t.trade_plan.bar_time) || t.last_bar_time || '').replace(/^\d{4}-/, '')).trim();
      return `
        <div onclick="selectNqCardTimeframe('${tf}')" style="background:${bgCol}; padding:5px 6px; border-radius:4px; border:1px solid ${borderCol}; cursor:pointer;">
          <div style="display:flex; justify-content:space-between; align-items:center; font-size:10px;">
            <strong style="color:#fff;">${tf.toUpperCase()}</strong>
            <span style="color:${dirColor}; font-weight:800;">${isHi ? '🔻HI' : '💎LO'} ${dom.toFixed(0)}%</span>
          </div>
          <div style="font-size:9px; color:#94a3b8; margin-top:2px;">
            H:${hi.toFixed(0)}% · L:${lo.toFixed(0)}%
          </div>
          <div style="font-size:8.5px; color:#fbbf24; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="Pivot / Active Setup Bar Time">
            🕒 ${tfBarTime || '--'}
          </div>
        </div>
      `;
    }).join('');
  }

  const planBox = document.getElementById('nq_intraday_plan_box');
  if (planBox) {
    const isShort = plan.direction === 'SHORT' || (Number(tfObj.prob_high_pct || 0) >= Number(tfObj.prob_low_pct || 0));
    const dirCol = isShort ? '#fda4af' : '#6ee7b7';
    const fullBarTime = plan.bar_time || tfObj.active_pivot_time || tfObj.last_bar_time || '--';
    const probNum = Number(plan.prob_pct || (isShort ? tfObj.prob_high_pct : tfObj.prob_low_pct) || 0);
    const detPx = Number(plan.entry_px || plan.trigger_price || tfObj.trigger_price || tfObj.last_close || 0);
    const extPx = Number(plan.extreme_price || tfObj.extreme_price || (isShort ? tfObj.high : tfObj.low) || 0);
    const mfeAtr = Number(plan.pred_mfe_atr || tfObj.pred_mfe_atr || 0);
    const mfePts = Number(plan.pred_mfe_pts || tfObj.pred_mfe_pts || 0);
    const maeAtr = Number(plan.pred_mae_atr || tfObj.pred_mae_atr || 0);
    const maePts = Number(plan.pred_mae_pts || tfObj.pred_mae_pts || 0);
    const ratioNum = Number(plan.pred_ratio || tfObj.pred_ratio || (maeAtr > 0 ? (mfeAtr / maeAtr) : 0));
    const hBars = plan.horizon_bars || 8;
    const hLabel = plan.horizon_label || `${hBars} bars`;
    const isFutures = Math.abs(detPx) >= 1000;
    const dec = isFutures ? 2 : 2;

    planBox.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid #1e293b; padding-bottom:5px; margin-bottom:5px; gap:6px; flex-wrap:wrap;">
        <span style="color:${dirCol}; font-weight:800; font-size:12px;">${isShort ? '🔻 SHORT PIVOT HIGH' : '💎 LONG PIVOT LOW'} (${(plan.tf || activeTfKey).toUpperCase()})</span>
        <span style="color:#fbbf24; font-weight:700; font-size:10.5px;">Conviction: ${probNum.toFixed(1)}% · Ratio: ${ratioNum > 0 ? ratioNum.toFixed(2) + 'x' : '--'}</span>
      </div>
      <div class="stat-list" style="gap:3px; font-size:10.5px;">
        <div class="stat-row"><span>🕒 Pivot Bar Time (ET)</span><b style="color:#fbbf24;">${fullBarTime}</b></div>
        ${detPx > 0 ? `<div class="stat-row"><span>🎯 Detection / Trigger Price</span><b style="color:#38bdf8;">${isFutures ? '' : '$'}${detPx.toFixed(dec)}</b></div>` : ''}
        ${extPx > 0 ? `<div class="stat-row"><span>📍 Bar Extreme Price (${isShort ? 'High' : 'Low'})</span><b style="color:#cbd5e1;">${isFutures ? '' : '$'}${extPx.toFixed(dec)}</b></div>` : ''}
        ${mfeAtr > 0 ? `<div class="stat-row"><span>📈 Expected Forward MFE (Favorable)</span><b style="color:#10b981;">+${mfeAtr.toFixed(2)}x ATR ${mfePts > 0 ? '(+' + mfePts.toFixed(1) + ' pt)' : ''}</b></div>` : ''}
        ${maeAtr > 0 ? `<div class="stat-row"><span>📉 Expected Forward MAE (Heat Buffer)</span><b style="color:#f43f5e;">-${maeAtr.toFixed(2)}x ATR ${maePts > 0 ? '(-' + maePts.toFixed(1) + ' pt)' : ''}</b></div>` : ''}
        <div class="stat-row"><span>⏱️ Evaluation Horizon</span><b style="color:#94a3b8;">${hBars} bars (${hLabel})</b></div>
      </div>
    `;
  }
}

function toggleFuturesPivotEmail(enableFlag) {
  const isEn = !!enableFlag;
  const cbTop = document.getElementById('cfg_futures_pivot_email');
  if (cbTop) cbTop.checked = isEn;
  try { localStorage.setItem('cfg_futures_pivot_email', isEn ? '1' : '0'); } catch(e){}
  persistChartSettings();
}

function toggleStockPivotEmail(enableFlag) {
  const isEn = !!enableFlag;
  const cbTop = document.getElementById('cfg_stock_pivot_email');
  if (cbTop) cbTop.checked = isEn;
  try { localStorage.setItem('cfg_stock_pivot_email', isEn ? '1' : '0'); } catch(e){}
  persistChartSettings();
}

function renderInfoPanel(data) {
  renderNqIntradayTradeCard(data);
  const pf = data.performance || {};
  const exh = data.exhaustion || {};
  const thrMap = getEffectivePivotThresholds(exh, pf);
  const isAutoThr = !!(document.getElementById('cfg_auto_vol_thresh')?.checked);

  // Render Universal 6-Model Structural & Major Reversal Swing-Pivot Card + Header Badge
  const hdrClimax = document.getElementById('hdr_climax_badge');
  const exhStatusBadge = document.getElementById('exh_status_badge');
  if (exh && exh.current_prob_pct !== undefined) {
    const pc = exh.pivots_current || {};
    const p5 = exh.pivots_5d_peak || {};
    const uh = pc.ut_high !== undefined ? pc.ut_high : exh.current_prob_pct;
    const ul = pc.ut_low || 0;
    const dh = pc.dt_high || 0;
    const dl = pc.dt_low || 0;
    const muh = pc.maj_ut_top || 0;
    const mdl = pc.maj_dt_low || 0;

    const uh5 = p5.ut_high !== undefined ? p5.ut_high : exh.peak_5d_prob_pct;
    const ul5 = p5.ut_low || 0;
    const dh5 = p5.dt_high || 0;
    const dl5 = p5.dt_low || 0;
    const muh5 = p5.maj_ut_top || 0;
    const mdl5 = p5.maj_dt_low || 0;
    const max5 = Math.max(uh5, ul5, dh5, dl5, muh5, mdl5);

    const reg = exh.regime === 'downtrend' ? 'DOWNTREND' : 'UPTREND';
    const regShort = exh.regime === 'downtrend' ? 'DT' : 'UT';
    const isClimax = exh.status === 'climax';
    const isPivLow = exh.status === 'pivot_low';
    const isElev = exh.status === 'elevated';
    const colorHex = isClimax ? '#f43f5e' : (isPivLow ? '#38bdf8' : (isElev ? '#f59e0b' : '#10b981'));
    const bgRgba = isClimax ? 'rgba(244,63,94,0.18)' : (isPivLow ? 'rgba(56,189,248,0.18)' : (isElev ? 'rgba(245,158,11,0.18)' : 'rgba(16,185,129,0.15)'));

    if (hdrClimax) {
      hdrClimax.style.display = 'inline-block';
      hdrClimax.style.background = bgRgba;
      hdrClimax.style.color = colorHex;
      hdrClimax.style.border = `1px solid ${colorHex}`;
      const hiNow = regShort === 'UT' ? uh : dh;
      const loNow = regShort === 'UT' ? ul : dl;
      hdrClimax.textContent = `🤖 High: ${hiNow.toFixed(0)}% | Low: ${loNow.toFixed(0)}%`;
    }

    const verTag = (exh.model_ver || 'v3').toUpperCase();
    exhStatusBadge.textContent = `${reg} · ${verTag}${isAutoThr ? ' · ⚡AUTO' : ''}`;
    exhStatusBadge.style.background = exh.regime === 'downtrend' ? 'rgba(239,68,68,0.18)' : 'rgba(16,185,129,0.18)';
    exhStatusBadge.style.color = exh.regime === 'downtrend' ? '#f87171' : '#34d399';
    exhStatusBadge.style.border = `1px solid ${exh.regime === 'downtrend' ? '#ef4444' : '#10b981'}`;

    document.getElementById('exh_curr_val').innerHTML = `<span style="color:${uh >= (thrMap.ut_high || 55) ? '#f43f5e' : '#cbd5e1'};">${uh.toFixed(1)}%</span>`;
    document.getElementById('exh_5d_val').textContent = `5D:${uh5.toFixed(0)}% · Thr:${Math.round(thrMap.ut_high || 55)}%`;

    const ulEl = document.getElementById('piv_ut_low_val');
    const ul5El = document.getElementById('piv_ut_low_5d');
    if (ulEl) ulEl.innerHTML = `<span style="color:${ul >= (thrMap.ut_low || 45) ? '#38bdf8' : '#cbd5e1'};">${ul.toFixed(1)}%</span>`;
    if (ul5El) ul5El.textContent = `5D:${ul5.toFixed(0)}% · Thr:${Math.round(thrMap.ut_low || 45)}%`;

    const dhEl = document.getElementById('piv_dt_high_val');
    const dh5El = document.getElementById('piv_dt_high_5d');
    if (dhEl) dhEl.innerHTML = `<span style="color:${dh >= (thrMap.dt_high || 55) ? '#c084fc' : '#cbd5e1'};">${dh.toFixed(1)}%</span>`;
    if (dh5El) dh5El.textContent = `5D:${dh5.toFixed(0)}% · Thr:${Math.round(thrMap.dt_high || 55)}%`;

    const dlEl = document.getElementById('piv_dt_low_val');
    const dl5El = document.getElementById('piv_dt_low_5d');
    if (dlEl) dlEl.innerHTML = `<span style="color:${dl >= (thrMap.dt_low || 50) ? '#4ade80' : '#cbd5e1'};">${dl.toFixed(1)}%</span>`;
    if (dl5El) dl5El.textContent = `5D:${dl5.toFixed(0)}% · Thr:${Math.round(thrMap.dt_low || 50)}%`;

    const muhEl = document.getElementById('piv_maj_ut_top_val');
    const muh5El = document.getElementById('piv_maj_ut_top_5d');
    if (muhEl) muhEl.innerHTML = `<span style="color:${muh >= (thrMap.maj_ut_top || 50) ? '#fbbf24' : '#cbd5e1'};">${muh.toFixed(1)}%</span>`;
    if (muh5El) muh5El.textContent = `5D:${muh5.toFixed(0)}% · Thr:${Math.round(thrMap.maj_ut_top || 50)}%`;

    const mdlEl = document.getElementById('piv_maj_dt_low_val');
    const mdl5El = document.getElementById('piv_maj_dt_low_5d');
    if (mdlEl) mdlEl.innerHTML = `<span style="color:${mdl >= (thrMap.maj_dt_low || 50) ? '#10b981' : '#cbd5e1'};">${mdl.toFixed(1)}%</span>`;
    if (mdl5El) mdl5El.textContent = `5D:${mdl5.toFixed(0)}% · Thr:${Math.round(thrMap.maj_dt_low || 50)}%`;

    const barEl = document.getElementById('exh_progress_bar');
    barEl.style.width = `${Math.min(100, Math.max(4, max5))}%`;
    barEl.style.background = colorHex;

    const bannerEl = document.getElementById('exh_action_banner');
    bannerEl.textContent = exh.action_label || '';
    bannerEl.style.color = colorHex;
    bannerEl.style.background = bgRgba;
    bannerEl.style.border = `1px solid ${colorHex}`;

    const subRowEl = document.getElementById('exh_submodels_row');
    if (subRowEl) {
      const ah = exh.at_high_prob_pct !== undefined ? exh.at_high_prob_pct : uh;
      const fb = exh.full_bar_prob_pct !== undefined ? exh.full_bar_prob_pct : uh;
      subRowEl.innerHTML = `<span class="${ah >= 50 ? 'neg' : 'neu'}">${ah.toFixed(1)}%</span> / <span class="${fb >= 50 ? 'neg' : 'neu'}">${fb.toFixed(1)}%</span>`;
    }
    updateIntrabarTriggerRow(exh);
    const rsiLow = exh.rsi14_low !== undefined ? exh.rsi14_low : exh.rsi5;
    document.getElementById('exh_rsi_row').innerHTML = `<span class="${exh.rsi14 >= 72 ? 'neg' : 'neu'}">${exh.rsi14}</span> (Hi) / <span class="${rsiLow <= 32 ? 'pos' : 'neu'}">${rsiLow}</span> (Lo)`;
    document.getElementById('exh_adr_stretch').textContent = `${exh.ext_ema10_adr >= 0 ? '+' : ''}${exh.ext_ema10_adr}x / ${exh.ext_ema20_adr >= 0 ? '+' : ''}${exh.ext_ema20_adr}x / ${exh.ext_sma50_adr >= 0 ? '+' : ''}${exh.ext_sma50_adr}x ADR`;
    const loWick = exh.lower_wick_pct !== undefined ? exh.lower_wick_pct : 0;
    document.getElementById('exh_wick_rvol').textContent = `${exh.upper_wick_pct}% up / ${loWick}% lo | ${exh.rvol}x RVOL`;
    const divTxt = exh.bearish_div ? '<span class="neg">⚠️ Bear Div</span>' : (exh.bullish_div ? '<span class="pos">💎 Bull Div</span>' : '<span class="neu">None</span>');
    document.getElementById('exh_consec_div').innerHTML = `${exh.consec_rsi_70}d RSI≥70 | ${divTxt}`;
    document.getElementById('exh_anchor_mode').textContent = exh.anchor_mode || '20E Swing Leg';
  } else if (hdrClimax) {
    hdrClimax.style.display = 'none';
  }

  // Render Volatility Contraction Card & Header Badge
  const hdrContr = document.getElementById('hdr_contraction_badge');
  const contrCard = document.getElementById('dc_contraction_card');
  const contr = (data.contractions && data.contractions.active) || null;
  if (contr && contr.is_contracting) {
    const cCol = contr.type_code === 1 ? '#10b981' : (contr.type_code === 3 ? '#38bdf8' : (contr.type_code === 4 ? '#f43f5e' : (contr.type_code === 2 ? '#f59e0b' : '#a855f7')));
    if (hdrContr) {
      hdrContr.style.display = 'inline-block';
      hdrContr.style.background = `${cCol}22`;
      hdrContr.style.color = cCol;
      hdrContr.style.border = `1px solid ${cCol}88`;
      hdrContr.textContent = `🌀 ${contr.type_name} (${contr.max_ratio}x)`;
      hdrContr.title = `${contr.detail} (Confirmed ${contr.age_bars} bars ago)`;
    }
    if (contrCard) {
      contrCard.style.display = 'flex';
      contrCard.style.borderColor = `${cCol}55`;
      const badge = document.getElementById('contr_status_badge');
      if (badge) {
        badge.textContent = contr.is_active ? 'ACTIVE COIL' : 'BROKEN OUT';
        badge.style.background = contr.is_active ? `${cCol}25` : 'rgba(239,68,68,0.2)';
        badge.style.color = contr.is_active ? cCol : '#f87171';
        badge.style.borderColor = contr.is_active ? `${cCol}66` : 'rgba(239,68,68,0.4)';
      }
      document.getElementById('contr_title').textContent = `${contr.type_name} · ${contr.max_ratio}x Ratio`;
      document.getElementById('contr_detail').textContent = contr.detail;
      document.getElementById('contr_ratio_val').textContent = `${contr.max_ratio}x`;
      document.getElementById('contr_ratio_val').style.color = cCol;
      document.getElementById('contr_age_val').textContent = `${contr.age_bars}d ago`;
      if (contr.box) {
        document.getElementById('contr_box_val').textContent = `$${contr.box.bottom.toFixed(2)} - $${contr.box.top.toFixed(2)}`;
      }
    }
  } else {
    if (hdrContr) hdrContr.style.display = 'none';
    if (contrCard) contrCard.style.display = 'none';
  }

  document.getElementById('perf_card_title').textContent = data.is_ratio ? '📊 Ratio Performance & Posture' : '📊 Performance & Relative Strength';
  const rsBadge = document.getElementById('info_rs_badge');
  if (pf.rs_score !== null && pf.rs_score !== undefined) {
    rsBadge.textContent = `RS ${pf.rs_score}`;
    rsBadge.className = `rs-badge ${pf.rs_score >= 85 ? 'elite' : 'strong'}`;
  } else {
    rsBadge.textContent = data.is_ratio ? 'RATIO' : 'INDEX';
    rsBadge.className = 'rs-badge';
  }

  document.getElementById('pf_1d').innerHTML = fmtPct(pf.ret_1d);
  document.getElementById('pf_1w').innerHTML = fmtPct(pf.ret_1w);
  if (document.getElementById('pf_3w')) document.getElementById('pf_3w').innerHTML = fmtPct(pf.ret_3w);
  document.getElementById('pf_1m').innerHTML = fmtPct(pf.ret_1m);
  document.getElementById('pf_3m').innerHTML = fmtPct(pf.ret_3m);
  document.getElementById('pf_6m').innerHTML = fmtPct(pf.ret_6m);
  document.getElementById('pf_ytd').innerHTML = fmtPct(pf.ret_ytd);
  document.getElementById('pf_1y').innerHTML = fmtPct(pf.ret_1y);
  document.getElementById('pf_adr').textContent = pf.adr_pct ? `${pf.adr_pct.toFixed(2)}%` : '--';

  document.getElementById('pf_alpha_spy').innerHTML = `${fmtPct(pf.alpha_spy_1m)} / ${fmtPct(pf.alpha_spy_3m)} / ${fmtPct(pf.alpha_spy_1y)}`;
  document.getElementById('pf_alpha_qqq').innerHTML = fmtPct(pf.alpha_qqq_3m);
  document.getElementById('pf_52w_hi').innerHTML = `${pf.hi_52w || '--'} (${fmtPct(pf.dist_52w_high)})`;
  document.getElementById('pf_dvol').textContent = pf.dvol_m ? `$${pf.dvol_m.toLocaleString()}M / day` : '--';
  document.getElementById('pf_stage2').innerHTML = pf.stage2
    ? '<span class="pos">✅ Stage 2 Uptrend (Above 20/50/200)</span>'
    : '<span class="neg">⚠️ Below Stage 2 Alignment</span>';
  document.getElementById('pf_ma_dists').innerHTML = `${fmtPct(pf[' dist_ema10_pct'])} / ${fmtPct(pf.dist_ema21_pct)} / ${fmtPct(pf.dist_sma50_pct)}`;
  const extEl = document.getElementById('pf_ext_sma50_adr');
  if (extEl) {
    if (pf.ext_sma50_adr != null) {
      const c = pf.ext_sma50_adr >= 0 ? 'pos' : 'neg';
      extEl.innerHTML = `<span class="${c}" style="font-weight:700;">${pf.ext_sma50_adr >= 0 ? '+' : ''}${pf.ext_sma50_adr.toFixed(2)}x ATR</span>`;
    } else {
      extEl.textContent = '--';
    }
  }

  // Ratio Side-by-Side Card
  const ratioCard = document.getElementById('ratio_compare_card');
  if (data.is_ratio && data.performance_a && data.performance_b) {
    ratioCard.style.display = 'flex';
    const a = data.performance_a;
    const b = data.performance_b;
    document.getElementById('ratio_compare_body').innerHTML = `
      <table style="width:100%; border-collapse:collapse; font-size:11px;">
        <thead>
          <tr style="border-bottom:1px solid #1e293b; color:#94a3b8; text-align:right;">
            <th style="text-align:left; padding:4px 0;">Metric</th>
            <th style="padding:4px; color:#38bdf8;">A: ${a.symbol}</th>
            <th style="padding:4px; color:#c084fc;">B: ${b.symbol}</th>
            <th style="padding:4px; color:#34d399;">Spread (A-B)</th>
          </tr>
        </thead>
        <tbody>
          <tr style="text-align:right;"><td style="text-align:left; padding:3px 0; color:#94a3b8;">1D Return</td><td>${fmtPct(a.ret_1d)}</td><td>${fmtPct(b.ret_1d)}</td><td>${fmtPct((a.ret_1d||0)-(b.ret_1d||0))}</td></tr>
          <tr style="text-align:right;"><td style="text-align:left; padding:3px 0; color:#94a3b8;">1M Return</td><td>${fmtPct(a.ret_1m)}</td><td>${fmtPct(b.ret_1m)}</td><td>${fmtPct((a.ret_1m||0)-(b.ret_1m||0))}</td></tr>
          <tr style="text-align:right;"><td style="text-align:left; padding:3px 0; color:#94a3b8;">3M Return</td><td>${fmtPct(a.ret_3m)}</td><td>${fmtPct(b.ret_3m)}</td><td>${fmtPct((a.ret_3m||0)-(b.ret_3m||0))}</td></tr>
          <tr style="text-align:right;"><td style="text-align:left; padding:3px 0; color:#94a3b8;">YTD Return</td><td>${fmtPct(a.ret_ytd)}</td><td>${fmtPct(b.ret_ytd)}</td><td>${fmtPct((a.ret_ytd||0)-(b.ret_ytd||0))}</td></tr>
          <tr style="text-align:right;"><td style="text-align:left; padding:3px 0; color:#94a3b8;">1Y Return</td><td>${fmtPct(a.ret_1y)}</td><td>${fmtPct(b.ret_1y)}</td><td>${fmtPct((a.ret_1y||0)-(b.ret_1y||0))}</td></tr>
          <tr style="text-align:right;"><td style="text-align:left; padding:3px 0; color:#94a3b8;">RS Score</td><td><b>${a.rs_score || '--'}</b></td><td><b>${b.rs_score || '--'}</b></td><td>--</td></tr>
        </tbody>
      </table>
    `;
  } else {
    ratioCard.style.display = 'none';
  }

  // Recent Strong EP Events Card
  const eps = (data.ep_events || []).slice().reverse();
  document.getElementById('ep_card_count').textContent = eps.length;
  const epList = document.getElementById('ep_events_list');
  if (!eps.length) {
    epList.innerHTML = '<div style="color:var(--muted); font-size:11px;">No qualifying EP events in current window.</div>';
  } else {
    epList.innerHTML = '';
    eps.slice(0, 15).forEach(ep => {
      const div = document.createElement('div');
      div.className = 'ep-item' + (ep.tier_badge === 'Tier 1 Ultra' ? ' tier1' : '');
      div.onclick = () => {
        if (ep.is_group_event && ep.symbol) {
          selectChartIdentifier(ep.symbol);
        }
      };
      div.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <div>
            <strong style="color:#fff;">${ep.symbol}</strong>
            <span style="color:#34d399; font-weight:700; margin-left:5px;">${ep.date}</span>
          </div>
          <span style="font-size:9px; font-weight:800; padding:1px 5px; border-radius:3px; background:rgba(16,185,129,0.2); color:#34d399;">${ep.tier_badge}</span>
        </div>
        <div style="display:flex; justify-content:space-between; margin-top:3px; font-size:11px; color:#cbd5e1;">
          <span>Gap: <b>+${ep.gap_pct}%</b> | RVOL: <b>${ep.rvol}x</b></span>
          <span>${ep.v2_prob_50 !== null && ep.v2_prob_50 !== undefined ? `V2 P(50%): <b>${ep.v2_prob_50}%</b>` : (ep.max_gain_20d !== null ? `20D Peak: +${ep.max_gain_20d}%` : '')}</span>
        </div>
      `;
      epList.appendChild(div);
    });
    if (data.catalyst && data.catalyst.headline) {
      const catDiv = document.createElement('div');
      catDiv.style.cssText = 'font-size:11px; color:#cbd5e1; background:#0b1019; padding:6px; border-radius:4px; border:1px solid #1e293b;';
      catDiv.innerHTML = `<strong>Latest Catalyst:</strong> ${data.catalyst.headline}`;
      epList.prepend(catDiv);
    }
  }

  // Sector & Theme Context + Constituents
  const ctx = data.context || {};
  const ctxBody = document.getElementById('group_context_body');
  let ctxHtml = '';
  if (ctx.sector_summary) {
    const s = ctx.sector_summary;
    ctxHtml += `
      <div style="background:#0b1019; padding:7px; border-radius:5px; border:1px solid #1e293b; cursor:pointer;" onclick="selectChartIdentifier('${s.id.replace(/'/g, "\\'")}')">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span style="color:#34d399; font-weight:800;">🏭 Sector: ${s.name}</span>
          <span class="rs-badge">Score ${s.score}</span>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:10px; color:#94a3b8; margin-top:4px;">
          <span>1M: ${fmtPct(s.m1_ret)} | 3M: ${fmtPct(s.m3_ret)} | YTD: ${fmtPct(s.ytd_ret)}</span>
          <span style="color:#38bdf8;">View Sector Chart →</span>
        </div>
      </div>
    `;
  }
  if (ctx.theme_summary) {
    const t = ctx.theme_summary;
    ctxHtml += `
      <div style="background:#0b1019; padding:7px; border-radius:5px; border:1px solid #1e293b; cursor:pointer;" onclick="selectChartIdentifier('${t.id.replace(/'/g, "\\'")}')">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <span style="color:#c084fc; font-weight:800;">🔥 Theme: ${t.name}</span>
          <span class="rs-badge">Score ${t.score}</span>
        </div>
        <div style="display:flex; justify-content:space-between; font-size:10px; color:#94a3b8; margin-top:4px;">
          <span>1M: ${fmtPct(t.m1_ret)} | 3M: ${fmtPct(t.m3_ret)} | ${t.archetype}</span>
          <span style="color:#38bdf8;">View Theme Chart →</span>
        </div>
      </div>
    `;
  }
  ctxBody.innerHTML = ctxHtml || '<div style="color:var(--muted); font-size:11px;">Broad Market / Multi-Sector Index</div>';

  const constList = document.getElementById('constituents_list');
  const peers = ctx.constituents || [];
  if (!peers.length) {
    constList.innerHTML = '<div style="color:var(--muted); font-size:11px;">No constituent stocks mapped.</div>';
  } else {
    constList.innerHTML = '';
    peers.forEach(p => {
      const row = document.createElement('div');
      row.className = 'picker-row';
      row.style.padding = '5px 8px';
      row.onclick = () => selectChartIdentifier(p.symbol);
      row.innerHTML = `
        <div>
          <strong style="color:#fff;">${p.symbol}</strong>
          <span style="color:var(--muted); font-size:10px; margin-left:5px;">${(p.name || '').slice(0, 22)}</span>
        </div>
        <div style="display:flex; align-items:center; gap:6px;">
          <span class="rs-badge ${p.rs_score >= 85 ? 'elite' : ''}">RS ${p.rs_score}</span>
          <span style="min-width:46px; text-align:right; font-weight:700;">${fmtPct(p.ret_1m)}</span>
        </div>
      `;
      constList.appendChild(row);
    });
  }
}

// ============================================================================
// Universal Asset Chooser Modal (Stocks, SPDR ETFs, Sectors, Themes)
// ============================================================================
function openAssetModal(leg) {
  modalTargetLeg = leg;
  document.getElementById('modal_picker_title').textContent = leg === 'a'
    ? 'Select Primary Asset / Numerator (Stock, SPDR ETF, Sector, or Theme)'
    : 'Select Ratio Denominator — Part B (Stock, SPDR ETF, Sector, or Theme)';
  document.getElementById('asset_modal').style.display = 'flex';
  document.getElementById('modal_search_input').value = '';
  renderModalResults();
  document.getElementById('modal_search_input').focus();
}

function closeAssetModal() {
  document.getElementById('asset_modal').style.display = 'none';
}

function setModalCategory(cat) {
  modalCategory = cat;
  ['all', 'etf', 'sector', 'theme', 'stock'].forEach(c => {
    document.getElementById(`mtab_${c}`).classList.toggle('active', c === cat);
  });
  renderModalResults();
}

let modalSearchTimer = null;
function renderModalResults() {
  clearTimeout(modalSearchTimer);
  const q = (document.getElementById('modal_search_input').value || '').trim();
  if (q.length >= 1) {
    modalSearchTimer = setTimeout(async () => {
      const data = await fetch(`/api/catalog?q=${encodeURIComponent(q)}&type=${modalCategory}&limit=120`).then(r => r.json());
      populateModalList(data);
    }, 120);
  } else {
    populateModalList(catalogData);
  }
}

function populateModalList(data) {
  const listEl = document.getElementById('modal_results_list');
  listEl.innerHTML = '';
  let combined = [];
  if (modalCategory === 'all' || modalCategory === 'etf') combined.push(...(data.etfs || []).slice(0, 35));
  if (modalCategory === 'all' || modalCategory === 'sector') combined.push(...(data.sectors || []).slice(0, 40));
  if (modalCategory === 'all' || modalCategory === 'theme') combined.push(...(data.themes || []).slice(0, 40));
  if (modalCategory === 'all' || modalCategory === 'stock') combined.push(...(data.stocks || []).slice(0, 80));

  combined.slice(0, 120).forEach(it => {
    const row = document.createElement('div');
    row.className = 'picker-row';
    row.onclick = () => {
      if (modalTargetLeg === 'a') {
        partA = it.id;
      } else {
        partB = it.id;
        isRatioMode = true;
      }
      closeAssetModal();
      syncRatioHeaderUI();
      loadChart();
    };
    const r1m = it.ret_1m || 0;
    const r3m = it.ret_3m || 0;
    row.innerHTML = `
      <div style="display:flex; align-items:center; gap:8px;">
        <span class="type-tag type-${it.type}">${it.type.toUpperCase()}</span>
        <div>
          <strong style="color:#fff; font-size:13px;">${it.type === 'sector' || it.type === 'theme' ? it.name : it.symbol}</strong>
          <span style="color:var(--muted); font-size:11px; margin-left:6px;">${it.type === 'sector' || it.type === 'theme' ? `(${it.member_count || 0} members)` : (it.name || '')}</span>
        </div>
      </div>
      <div style="display:flex; align-items:center; gap:10px;">
        <span class="rs-badge ${(it.rs_score || 0) >= 85 ? 'elite' : ''}">RS ${it.rs_score || 50}</span>
        <span style="font-size:11px;">1M: ${fmtPct(r1m)}</span>
        <span style="font-size:11px;">3M: ${fmtPct(r3m)}</span>
      </div>
    `;
    listEl.appendChild(row);
  });
}

// ============================================================================
// Panel Toggles & Fullscreen
// ============================================================================
function toggleInfoPanel() {
  const ws = document.getElementById('main_workspace');
  ws.classList.toggle('info-closed');
  document.getElementById('btn_toggle_info').classList.toggle('active', !ws.classList.contains('info-closed'));
  setTimeout(() => {
    const c = document.getElementById('chart_tv');
    chart.applyOptions({ width: c.clientWidth, height: c.clientHeight });
    resizeCanvas();
    scheduleLarssonRender();
  }, 50);
}

function toggleSettingsBar() {
  const bar = document.getElementById('settings_bar');
  bar.style.display = bar.style.display === 'none' ? 'flex' : 'none';
  document.getElementById('btn_settings_bar').classList.toggle('active', bar.style.display !== 'none');
}

function toggleDrawBar() {
  const bar = document.getElementById('draw_bar');
  bar.style.display = bar.style.display === 'none' ? 'flex' : 'none';
  document.getElementById('btn_draw_bar').classList.toggle('active', bar.style.display !== 'none');
}

function toggleFullscreenChart() {
  const ws = document.getElementById('main_workspace');
  ws.classList.toggle('fullscreen-chart');
  const isFull = ws.classList.contains('fullscreen-chart');
  const btn = document.getElementById('btn_fullscreen');
  if (btn) {
    btn.classList.toggle('active', isFull);
    btn.textContent = isFull ? '🗗 Restore' : '⛶ Enlarge';
  }
  const topBtn = document.getElementById('btn_top_fullscreen');
  if (topBtn) {
    topBtn.classList.toggle('active', isFull);
    topBtn.textContent = isFull ? '🗗 Restore Chart' : '⛶ Enlarge Chart';
  }
  const stageBtn = document.getElementById('btn_stage_fullscreen');
  if (stageBtn) {
    stageBtn.classList.toggle('active', isFull);
    stageBtn.textContent = isFull ? '🗗 Restore' : '⛶ Enlarge';
  }
  setTimeout(() => {
    const c = document.getElementById('chart_tv');
    const stg = c ? c.parentElement : null;
    if (chart && stg) {
      chart.applyOptions({ width: stg.clientWidth, height: stg.clientHeight });
    }
    resizeCanvas();
    scheduleLarssonRender();
  }, 50);
}

// ============================================================================
// Interactive Drawing Tools Canvas
// ============================================================================
function resizeCanvas() {
  const canvas = document.getElementById('draw_canvas');
  if (!canvas || !canvas.parentElement) return;
  canvas.width = canvas.parentElement.clientWidth;
  canvas.height = canvas.parentElement.clientHeight;
  renderAllDrawings();
}

function setDrawTool(tool) {
  drawTool = tool;
  ['cursor', 'line', 'ray', 'hline', 'box', 'fib', 'measure'].forEach(t => {
    document.getElementById(`dtool_${t}`)?.classList.toggle('active', t === tool);
  });
  const canvas = document.getElementById('draw_canvas');
  canvas.style.pointerEvents = tool === 'cursor' ? 'none' : 'auto';
}

function initDrawingEvents() {
  const canvas = document.getElementById('draw_canvas');
  canvas.addEventListener('mousedown', e => {
    if (drawTool === 'cursor') return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    const price = candleSeries.coordinateToPrice(y);
    const time = chart.timeScale().coordinateToTime(x);

    if (drawTool === 'hline') {
      drawings.push({ type: 'hline', price, color: '#38bdf8' });
      saveAnnotations();
      renderAllDrawings();
      setDrawTool('cursor');
      return;
    }

    isDrawing = true;
    currentDrawing = { type: drawTool, x1: x, y1: y, t1: time, p1: price, x2: x, y2: y, t2: time, p2: price };
  });

  canvas.addEventListener('mousemove', e => {
    if (!isDrawing || !currentDrawing) return;
    const rect = canvas.getBoundingClientRect();
    currentDrawing.x2 = e.clientX - rect.left;
    currentDrawing.y2 = e.clientY - rect.top;
    currentDrawing.t2 = chart.timeScale().coordinateToTime(currentDrawing.x2);
    currentDrawing.p2 = candleSeries.coordinateToPrice(currentDrawing.y2);
    renderAllDrawings();
  });

  window.addEventListener('mouseup', () => {
    if (isDrawing && currentDrawing) {
      isDrawing = false;
      drawings.push(currentDrawing);
      currentDrawing = null;
      saveAnnotations();
      renderAllDrawings();
    }
  });
}

function resolveCoords(d) {
  let x1 = d.x1, y1 = d.y1, x2 = d.x2, y2 = d.y2;
  const ts = chart ? chart.timeScale() : null;
  if (ts && d.t1) {
    const cx1 = ts.timeToCoordinate(d.t1);
    if (cx1 !== null) x1 = cx1;
  }
  if (d.p1 !== undefined && d.p1 !== null) {
    const cy1 = candleSeries.priceToCoordinate(d.p1);
    if (cy1 !== null) y1 = cy1;
  }
  if (ts && d.t2) {
    const cx2 = ts.timeToCoordinate(d.t2);
    if (cx2 !== null) x2 = cx2;
  }
  if (d.p2 !== undefined && d.p2 !== null) {
    const cy2 = candleSeries.priceToCoordinate(d.p2);
    if (cy2 !== null) y2 = cy2;
  }
  return { x1, y1, x2, y2 };
}

function renderAllDrawings() {
  const canvas = document.getElementById('draw_canvas');
  if (!canvas || !candleSeries) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  // 1. Draw Volatility Contraction Pattern zone if present on active chart
  if (currentChartData && currentChartData.contractions && currentChartData.contractions.patterns && currentChartData.contractions.patterns.length > 0) {
    const cp = currentChartData.contractions.patterns[0];
    if (cp && cp.box && chart) {
      try {
        const x1 = chart.timeScale().timeToCoordinate(cp.box.start_date);
        const x2 = chart.timeScale().timeToCoordinate(cp.box.end_date);
        const yTop = candleSeries.priceToCoordinate(cp.box.top);
        const yBot = candleSeries.priceToCoordinate(cp.box.bottom);
        if (x1 !== null && x2 !== null && yTop !== null && yBot !== null) {
          const cCol = cp.type_code === 1 ? '#10b981' : (cp.type_code === 3 ? '#38bdf8' : (cp.type_code === 4 ? '#f43f5e' : '#a855f7'));
          ctx.fillStyle = `${cCol}15`;
          ctx.strokeStyle = cCol;
          ctx.lineWidth = 1.4;
          ctx.setLineDash([4, 4]);
          const bx = Math.min(x1, x2);
          const bw = Math.max(10, Math.abs(x2 - x1));
          const by = Math.min(yTop, yBot);
          const bh = Math.max(10, Math.abs(yBot - yTop));
          ctx.fillRect(bx, by, bw, bh);
          ctx.strokeRect(bx, by, bw, bh);
          ctx.setLineDash([]);
          ctx.fillStyle = cCol;
          ctx.font = 'bold 10px monospace';
          ctx.fillText(`⚡ ${cp.type_name} (${cp.max_ratio}x)`, bx + 6, by + 13);
        }
      } catch (e) {}
    }
  }

  const all = currentDrawing ? [...drawings, currentDrawing] : drawings;
  all.forEach(d => {
    if (d.type === 'hline') {
      const y = candleSeries.priceToCoordinate(d.price);
      if (y !== null) {
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvas.width, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#38bdf8';
        ctx.font = '10px monospace';
        ctx.fillText(d.price.toFixed(2), canvas.width - 62, y - 4);
      }
      return;
    }

    const { x1, y1, x2, y2 } = resolveCoords(d);
    if (x1 === undefined || y1 === undefined || x2 === undefined || y2 === undefined) return;

    if (d.type === 'line' || d.type === 'ray' || d.type === 'measure') {
      ctx.strokeStyle = d.type === 'measure' ? '#f59e0b' : '#38bdf8';
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      if (d.type === 'ray' && x2 !== x1) {
        const slope = (y2 - y1) / (x2 - x1);
        const targetX = x2 > x1 ? canvas.width : 0;
        const targetY = y1 + slope * (targetX - x1);
        ctx.lineTo(targetX, targetY);
      } else {
        ctx.lineTo(x2, y2);
      }
      ctx.stroke();

      if (d.type === 'measure' && d.p1 && d.p2) {
        const pct = ((d.p2 / d.p1 - 1) * 100);
        ctx.fillStyle = pct >= 0 ? '#34d399' : '#f87171';
        ctx.font = 'bold 11px monospace';
        ctx.fillText(`${pct >= 0 ? '+' : ''}${pct.toFixed(2)}%`, x2 + 6, y2 - 6);
      }
    } else if (d.type === 'box') {
      ctx.fillStyle = 'rgba(56, 189, 248, 0.12)';
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 1.2;
      ctx.fillRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
      ctx.strokeRect(Math.min(x1, x2), Math.min(y1, y2), Math.abs(x2 - x1), Math.abs(y2 - y1));
    } else if (d.type === 'fib' && d.p1 && d.p2) {
      const levels = [0, 0.382, 0.5, 0.618, 1];
      levels.forEach(lv => {
        const p = d.p1 + (d.p2 - d.p1) * lv;
        const y = candleSeries.priceToCoordinate(p);
        if (y !== null) {
          ctx.strokeStyle = lv === 0.5 || lv === 0.618 ? '#f59e0b' : 'rgba(148,163,184,0.6)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(Math.min(x1, x2), y);
          ctx.lineTo(Math.max(x1, x2), y);
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.fillStyle = '#cbd5e1';
          ctx.font = '9px monospace';
          ctx.fillText(`${(lv * 100).toFixed(1)}% (${p.toFixed(2)})`, Math.max(x1, x2) + 4, y + 3);
        }
      });
    }
  });
}

function undoLastDrawing() {
  drawings.pop();
  saveAnnotations();
  renderAllDrawings();
}

function clearAllDrawings() {
  drawings = [];
  saveAnnotations();
  renderAllDrawings();
}

function loadAnnotations(sym) {
  fetch(`/api/annotations?symbol=${encodeURIComponent(sym)}`)
    .then(r => r.json())
    .then(d => {
      drawings = d.drawings || [];
      renderAllDrawings();
    })
    .catch(() => { drawings = []; renderAllDrawings(); });
}

function saveAnnotations() {
  fetch('/api/annotations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol: getActiveChartIdentifier(), drawings })
  });
}

// Keyboard navigation
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
  if (e.key === '/' || ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k')) {
    e.preventDefault();
    openAssetModal('a');
  } else if (e.key === 'Escape') {
    closeAssetModal();
    setDrawTool('cursor');
    const ws = document.getElementById('main_workspace');
    if (ws && ws.classList.contains('fullscreen-chart')) {
      toggleFullscreenChart();
    }
  } else if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    e.preventDefault();
    const grp = getActiveWatchlistGroup();
    if (!grp || !grp.items || !grp.items.length) return;
    const cur = getActiveChartIdentifier();
    let idx = grp.items.findIndex(i => i.id === cur);
    const delta = e.key === 'ArrowDown' ? 1 : -1;
    idx = (idx + delta + grp.items.length) % grp.items.length;
    selectChartIdentifier(grp.items[idx].id);
  }
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    settings = load_watchlist_chart_settings()
    settings_json = json.dumps(settings)
    html = HTML_TEMPLATE.replace("__INITIAL_SETTINGS_PLACEHOLDER__", settings_json)
    return html


def main():
    parser = argparse.ArgumentParser(description="EP Universal Chart Viewer, Ratio Analyzer & Watchlist Studio")
    parser.add_argument("--port", type=int, default=8789, help="Port to serve on (default: 8789)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    args = parser.parse_args()

    print(f"Starting EP Universal Chart Viewer & Watchlist Studio on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
