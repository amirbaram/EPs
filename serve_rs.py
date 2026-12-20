#!/usr/bin/env python3
"""serve_rs.py — Relative Strength (RS) Universe Explorer & Technical Workspace.

Institutional 3-pane web workspace (running on port 8786) dedicated to calculating
and exploring Relative Strength (RS) scores across the full universe of stocks:
- Left Pane: Sortable & Filterable Stock Table (Rank, Symbol, Name, RS Score, Returns, ADR, $Vol, Sector, Theme)
  Sorted by RS Score (highest on top) by default.
- Center Pane: Interactive LightweightCharts Candlestick Engine with EMA10/20, SMA50/200,
  Larsson Ribbon, Volume + 20-MA, Relative Strength (RS) Line vs SPY, drawing tools, and fullscreen mode.
- Right Pane: Comprehensive Multi-Asset Dossier (Stock RS & Technical Posture, Sector Performance & Institutional Flow,
  Theme Performance & Thematic Archetype, and Peer Group Leaders).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request
from flask.json.provider import DefaultJSONProvider

import build_rs_history
import config
import contraction_engine
import datastore
import ep_catalyst_enricher
import indicators
import labels
import scanner_core
import thematic_engine


class SafeJSONProvider(DefaultJSONProvider):
    """
    Sanitizes float('nan'), float('inf'), and -float('inf') to None (null)
    to enforce RFC 8259 compliance and prevent browser JSON.parse() SyntaxErrors.
    """
    def dumps(self, obj, **kwargs):
        def sanitize(o):
            if isinstance(o, float):
                return None if (math.isnan(o) or math.isinf(o)) else o
            elif isinstance(o, dict):
                return {k: sanitize(v) for k, v in o.items()}
            elif isinstance(o, list):
                return [sanitize(v) for v in o]
            elif isinstance(o, tuple):
                return [sanitize(v) for v in o]
            elif isinstance(o, np.generic):
                val = o.item()
                if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
                    return None
                return val
            return o
        return super().dumps(sanitize(obj), **kwargs)


app = Flask(__name__)
app.json = SafeJSONProvider(app)

DATA_PATH = Path("data/simulations/rs_universe_scores.parquet")
EP_STUDY_PATH = Path("data/simulations/ep_combined_study_scored.parquet")
ANNOTATIONS_DIR = Path("data/annotations")
ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)

DF: Optional[pd.DataFrame] = None
EP_DF: Optional[pd.DataFrame] = None
NAMES_MAP: Dict[str, str] = {}
ETF_MAP: Dict[str, bool] = {}


def load_universe_metadata():
    global NAMES_MAP, ETF_MAP
    if not NAMES_MAP and config.UNIVERSE_FILE.exists():
        try:
            udf = pd.read_csv(config.UNIVERSE_FILE)
            NAMES_MAP = dict(zip(udf["symbol"], udf["name"]))
            ETF_MAP = dict(zip(udf["symbol"], udf.get("etf", False)))
        except Exception as e:
            print(f"Warning: could not load universe metadata: {e}")


def get_ep_df() -> pd.DataFrame:
    global EP_DF
    if EP_DF is None:
        if EP_STUDY_PATH.exists():
            try:
                EP_DF = pd.read_parquet(EP_STUDY_PATH)
            except Exception as e:
                print(f"Warning: could not load EP study dataset: {e}")
                EP_DF = pd.DataFrame()
        else:
            EP_DF = pd.DataFrame()
    return EP_DF


def compute_universe_rs(force: bool = False) -> pd.DataFrame:
    """Computes standard IBD/O'Neil style Relative Strength (RS) scores across the universe.
    Weighted Performance = 40% 3M + 20% 6M + 20% 9M + 20% 1Y.
    Percentile Rank = 1 to 99 across active universe.
    Caches result to data/simulations/rs_universe_scores.parquet.
    """
    global DF
    if not force and DATA_PATH.exists():
        try:
            print(f"Loading cached RS universe scores from {DATA_PATH}...")
            DF = pd.read_parquet(DATA_PATH)
            if DF is not None and not DF.empty and "contraction_score" not in DF.columns:
                DF = contraction_engine.enrich_dataframe_with_contraction(DF)
                try:
                    DF.to_parquet(DATA_PATH, index=False)
                except Exception:
                    pass
            print(f"Loaded {len(DF)} stocks with RS scores.")
            return DF
        except Exception as e:
            print(f"Failed to read cache {DATA_PATH}: {e}. Recomputing...")

    print("Computing Relative Strength (RS) scores across universe...")
    t0 = time.time()
    labels.load()
    load_universe_metadata()

    spy_bars = datastore.load_bars("SPY")
    if spy_bars is None or spy_bars.empty:
        spy_last_date = pd.Timestamp.now().strftime("%Y-%m-%d")
        spy_ret_1m = spy_ret_3m = spy_ret_1y = 0.0
    else:
        spy_last_date = spy_bars.index[-1].strftime("%Y-%m-%d")
        spy_c = spy_bars["close"].to_numpy(dtype=np.float64)
        spy_ret_1m = (spy_c[-1] / spy_c[-21] - 1.0) * 100 if len(spy_c) >= 21 else 0.0
        spy_ret_3m = (spy_c[-1] / spy_c[-63] - 1.0) * 100 if len(spy_c) >= 63 else 0.0
        spy_ret_1y = (spy_c[-1] / spy_c[-252] - 1.0) * 100 if len(spy_c) >= 252 else 0.0

    import universe as uni
    active_set = uni.active_symbols()
    if active_set:
        symbols = sorted(s for s in datastore.list_symbols() if s in active_set and not uni.is_future(s))
        print(f"Filtered to institutional active universe: {len(symbols)} symbols.")
    else:
        symbols = [s for s in datastore.list_symbols() if not uni.is_future(s)]

    def _normalize_split_seams(c: np.ndarray, o: np.ndarray, v: np.ndarray) -> np.ndarray:
        n = len(c)
        if n < 10:
            return c
        c_adj = c.copy()
        v_series = pd.Series(v)
        v_ma10 = v_series.shift(1).rolling(10, min_periods=3).median().to_numpy()
        for i in range(n - 1):
            if c_adj[i] <= 0 or o[i + 1] <= 0:
                continue
            rp = o[i + 1] / c_adj[i]
            rv = v[i + 1] / v_ma10[i + 1] if v_ma10[i + 1] > 0 else 1.0
            if (rp >= 1.85 and rv <= 0.70 and (rp * rv) <= 3.5) or (rp <= 0.55 and rv >= 1.4 and (rp * rv) <= 3.5):
                c_adj[:i + 1] *= rp
        return c_adj

    def _worker(sym: str) -> Optional[Dict[str, Any]]:
        try:
            df = datastore.load_bars(sym)
            if df is None or len(df) < 20:
                return None
            c = df["close"].to_numpy(dtype=np.float64)
            v = df["volume"].to_numpy(dtype=np.float64)
            h = df["high"].to_numpy(dtype=np.float64)
            l = df["low"].to_numpy(dtype=np.float64)
            o = df["open"].to_numpy(dtype=np.float64)
            n = len(c)
            last_date = df.index[-1].strftime("%Y-%m-%d")
            last_close = c[-1]

            # Normalize any unback-adjusted split seams
            c_norm = _normalize_split_seams(c, o, v)

            r_1d = (c_norm[-1] / c_norm[-2] - 1.0) * 100 if n >= 2 else 0.0
            r_1w = (c_norm[-1] / c_norm[-5] - 1.0) * 100 if n >= 5 else 0.0
            r_1m = (c_norm[-1] / c_norm[-21] - 1.0) * 100 if n >= 21 else 0.0
            r_3m = (c_norm[-1] / c_norm[-63] - 1.0) * 100 if n >= 63 else 0.0
            r_6m = (c_norm[-1] / c_norm[-126] - 1.0) * 100 if n >= 126 else r_3m
            r_9m = (c_norm[-1] / c_norm[-189] - 1.0) * 100 if n >= 189 else r_6m
            r_1y = (c_norm[-1] / c_norm[-252] - 1.0) * 100 if n >= 252 else r_9m

            # Weighted RS: 40% 3M, 20% 6M, 20% 9M, 20% 1Y
            raw_rs = 0.40 * r_3m + 0.20 * r_6m + 0.20 * r_9m + 0.20 * r_1y

            alpha_1m = r_1m - spy_ret_1m
            alpha_3m = r_3m - spy_ret_3m
            alpha_1y = r_1y - spy_ret_1y

            hi_window = min(252, n)
            hi_52w = float(np.max(h[-hi_window:]))
            lo_52w = float(np.min(l[-hi_window:]))
            dist_52w_high = (last_close / hi_52w - 1.0) * 100 if hi_52w > 0 else 0.0

            daily_rng = (h[-min(20, n):] - l[-min(20, n):]) / c[-min(20, n):] * 100
            adr_pct = float(np.mean(daily_rng))

            vol_50 = float(np.mean(v[-min(50, n):]))
            dvol_20 = float(np.mean(c[-min(20, n):] * v[-min(20, n):])) / 1e6

            # Moving averages for posture
            ema10 = float(pd.Series(c).ewm(span=10, adjust=False).mean().iloc[-1])
            ema20 = float(pd.Series(c).ewm(span=20, adjust=False).mean().iloc[-1])
            sma50 = float(pd.Series(c).rolling(50).mean().iloc[-1]) if n >= 50 else ema20
            sma200 = float(pd.Series(c).rolling(200).mean().iloc[-1]) if n >= 200 else sma50

            daily_atr = float(last_close * (adr_pct / 100.0)) if adr_pct > 0 else 0.0
            ext_sma50_adr = round((last_close - sma50) / daily_atr, 2) if daily_atr > 0 else 0.0

            above_10 = bool(last_close >= ema10)
            above_20 = bool(last_close >= ema20)
            above_50 = bool(last_close >= sma50)
            above_200 = bool(last_close >= sma200)
            stage2 = bool(last_close >= ema10 >= ema20 >= sma50 >= sma200)

            sec = labels.sector(sym) or "Unknown"
            thms = labels.themes(sym) or []
            thm = thms[0] if thms else "General"
            is_etf = bool(ETF_MAP.get(sym, False))

            return {
                "symbol": sym,
                "name": NAMES_MAP.get(sym, sym),
                "is_etf": is_etf,
                "last_date": last_date,
                "close": round(float(last_close), 2),
                "ret_1d": round(float(r_1d), 2),
                "ret_1w": round(float(r_1w), 2),
                "ret_1m": round(float(r_1m), 2),
                "ret_3m": round(float(r_3m), 2),
                "ret_6m": round(float(r_6m), 2),
                "ret_1y": round(float(r_1y), 2),
                "alpha_1m": round(float(alpha_1m), 2),
                "alpha_3m": round(float(alpha_3m), 2),
                "alpha_1y": round(float(alpha_1y), 2),
                "raw_rs": float(raw_rs),
                "adr_pct": round(adr_pct, 2),
                "sma50": round(float(sma50), 2),
                "ext_sma50_adr": ext_sma50_adr,
                "avg_vol_50": int(vol_50),
                "dvol_m": round(dvol_20, 2),
                "hi_52w": round(hi_52w, 2),
                "lo_52w": round(lo_52w, 2),
                "dist_52w_high": round(dist_52w_high, 2),
                "above_10": above_10,
                "above_20": above_20,
                "above_50": above_50,
                "above_200": above_200,
                "stage2": stage2,
                "sector": sec,
                "theme": thm,
                "themes": ", ".join(thms) if thms else thm,
                "bars_count": n,
            }
        except Exception:
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        results = list(executor.map(_worker, symbols))

    valid = [r for r in results if r is not None]
    if not valid:
        print("Warning: no valid symbols found.")
        DF = pd.DataFrame()
        return DF

    df_calc = pd.DataFrame(valid)

    # Filter active tickers within 15 calendar days of SPY's last date
    active_cutoff = pd.to_datetime(spy_last_date) - pd.Timedelta(days=15)
    df_calc["last_dt"] = pd.to_datetime(df_calc["last_date"])
    df_active = df_calc[df_calc["last_dt"] >= active_cutoff].copy()

    # Enforce active universe membership and eliminate futures
    if active_set:
        df_active = df_active[df_active["symbol"].isin(active_set) & (~df_active["symbol"].str.endswith("=F"))].copy()

    # Percentile ranking 1 to 99
    common_mask = ~df_active["is_etf"]
    df_active["rs_score"] = 50
    if common_mask.sum() > 0:
        df_active.loc[common_mask, "rs_score"] = (
            df_active.loc[common_mask, "raw_rs"].rank(pct=True) * 98 + 1
        ).round().astype(int)

    etf_mask = df_active["is_etf"]
    if etf_mask.sum() > 0:
        df_active.loc[etf_mask, "rs_score"] = (
            df_active.loc[etf_mask, "raw_rs"].rank(pct=True) * 98 + 1
        ).round().astype(int)

    # Sort highest RS score on top
    df_active = df_active.sort_values("rs_score", ascending=False).reset_index(drop=True)
    df_active["rank"] = df_active.index + 1

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_to_save = df_active.drop(columns=["last_dt"])
    try:
        df_to_save = contraction_engine.enrich_dataframe_with_contraction(df_to_save, force_refresh=force)
    except Exception as e:
        print(f"Warning: contraction enrichment skipped ({e})")
    df_to_save.to_parquet(DATA_PATH)
    DF = df_to_save
    print(f"Saved {len(DF)} stocks with RS scores to {DATA_PATH} in {time.time()-t0:.2f}s.")
    return DF


def get_df() -> pd.DataFrame:
    global DF
    if DF is None:
        DF = compute_universe_rs(force=False)
    elif not DF.empty and "contraction_score" not in DF.columns:
        try:
            DF = contraction_engine.enrich_dataframe_with_contraction(DF)
        except Exception:
            pass
    return DF


@app.route("/api/recompute_rs", methods=["GET", "POST"])
def api_recompute_rs():
    global DF
    DF = compute_universe_rs(force=True)
    return jsonify({
        "status": "ok",
        "stocks_count": len(DF),
        "max_date": str(DF["last_date"].max()) if not DF.empty else "",
        "top_stocks": DF[["rank", "symbol", "rs_score", "close"]].head(5).to_dict(orient="records"),
    })


@app.route("/api/reload_dataset", methods=["GET", "POST"])
def api_reload_dataset():
    global DF
    DF = None
    df = get_df()
    return jsonify({
        "status": "ok",
        "stocks_count": len(df),
        "max_date": str(df["last_date"].max()) if not df.empty else ""
    })



@app.route("/api/dates")
def api_dates():
    dates = build_rs_history.list_available_dates()
    return jsonify({
        "dates": dates,
        "latest": dates[-1] if dates else "",
        "count": len(dates),
    })


@app.route("/api/stocks")
def api_stocks():
    target_date = request.args.get("date", "").strip()
    is_historical = False
    if target_date and target_date.lower() != "latest":
        df = build_rs_history.load_rs_history(target_date)
        if not df.empty:
            is_historical = True
        else:
            df = get_df()
    else:
        df = get_df()

    if df.empty:
        return jsonify({
            "stocks": [],
            "total_count": 0,
            "selected_date": target_date,
            "is_historical": False,
            "kpis": {
                "total": 0, "rs90_count": 0, "rs80_count": 0,
                "stage2_count": 0, "near_high_count": 0,
                "spy_1m": 0.0, "spy_3m": 0.0, "spy_1y": 0.0
            },
            "sectors": [], "themes": []
        })

    # SPY benchmark stats
    spy_bars = datastore.load_bars("SPY")
    if spy_bars is not None and not spy_bars.empty:
        spy_sub = spy_bars.loc[:target_date] if is_historical else spy_bars
        if not spy_sub.empty:
            sc = spy_sub["close"].to_numpy(dtype=np.float64)
            spy_1m = round(float((sc[-1] / sc[-21] - 1.0) * 100), 2) if len(sc) >= 21 else 0.0
            spy_3m = round(float((sc[-1] / sc[-63] - 1.0) * 100), 2) if len(sc) >= 63 else 0.0
            spy_1y = round(float((sc[-1] / sc[-252] - 1.0) * 100), 2) if len(sc) >= 252 else 0.0
        else:
            spy_1m = spy_3m = spy_1y = 0.0
    else:
        spy_1m = spy_3m = spy_1y = 0.0

    q = df.copy()
    if "last_date" not in q.columns and "date" in q.columns:
        q["last_date"] = pd.to_datetime(q["date"]).dt.strftime("%Y-%m-%d")

    # Enforce active universe membership for served stocks
    import universe as uni
    active_set = uni.active_symbols()
    if active_set:
        q = q[q["symbol"].isin(active_set) & (~q["symbol"].str.endswith("=F"))].copy()

    # Universe type filter
    u_type = request.args.get("universe_type", "common").strip().lower()
    if u_type == "common":
        q = q[~q["is_etf"]]
    elif u_type == "etf":
        q = q[q["is_etf"]]

    # Min RS score filter
    min_rs = request.args.get("min_rs", "").strip()
    if min_rs.isdigit():
        q = q[q["rs_score"] >= int(min_rs)]

    # Min Dollar Volume filter
    min_dvol = request.args.get("min_dvol", "").strip()
    if min_dvol:
        try:
            q = q[q["dvol_m"] >= float(min_dvol)]
        except ValueError:
            pass

    # Sector filter
    sector_filt = request.args.get("sector", "").strip()
    if sector_filt and sector_filt != "all":
        q = q[q["sector"] == sector_filt]

    # Theme filter
    theme_filt = request.args.get("theme", "").strip()
    if theme_filt and theme_filt != "all":
        if "themes" in q.columns:
            q = q[(q["theme"] == theme_filt) | q["themes"].str.contains(theme_filt, na=False)]
        else:
            q = q[q["theme"] == theme_filt]

    # Trend Posture filter
    trend = request.args.get("trend", "all").strip().lower()
    if trend == "stage2":
        q = q[q["stage2"]]
    elif trend == "above_50":
        q = q[q["above_50"]]
    elif trend == "above_200":
        q = q[q["above_200"]]
    elif trend == "near_high":
        q = q[q["dist_52w_high"] >= -15.0]

    # Search query
    search = request.args.get("search", "").strip().upper()
    if search:
        q = q[q["symbol"].str.contains(search, na=False) | q["name"].str.upper().str.contains(search, na=False)]

    # Contraction filters (safely no-op when absent on historical RS tables)
    min_coil_raw = request.args.get("min_coil", "").strip()
    if min_coil_raw and "contraction_score" in q.columns:
        try:
            q = q[q["contraction_score"].fillna(-1.0) >= float(min_coil_raw)]
        except ValueError:
            pass

    coil_tier = request.args.get("coil_tier", "all").strip().lower()
    if coil_tier and coil_tier != "all" and "contraction_score" in q.columns:
        not_pinned = (
            ~q["is_buyout_pin"].fillna(False).astype(bool)
            if "is_buyout_pin" in q.columns
            else pd.Series(True, index=q.index)
        )
        if coil_tier == "coil_a_plus":
            q = q[not_pinned & (q["contraction_score"].fillna(-1.0) >= 80.0)]
        elif coil_tier == "coiling_plus":
            q = q[not_pinned & (q["contraction_score"].fillna(-1.0) >= 65.0)]
        elif coil_tier == "tightening_plus":
            q = q[not_pinned & (q["contraction_score"].fillna(-1.0) >= 50.0)]
        elif coil_tier == "in_squeeze" and "squeeze_bars" in q.columns:
            q = q[q["squeeze_bars"].fillna(0) > 0]
        elif coil_tier == "exclude_pinned":
            if "contraction_tier" in q.columns:
                q = q[not_pinned & (q["contraction_tier"] != "Pinned")]
            else:
                q = q[not_pinned]

    min_accum_raw = request.args.get("min_accum", "").strip()
    if min_accum_raw and "accum_score" in q.columns:
        try:
            q = q[q["accum_score"].fillna(-1.0) >= float(min_accum_raw)]
        except ValueError:
            pass

    # Sorting
    sort_by = request.args.get("sort_by", "rs_score").strip()
    sort_dir = request.args.get("sort_dir", "desc").strip().lower()
    ascending = (sort_dir == "asc")
    if sort_by in q.columns:
        q = q.sort_values(sort_by, ascending=ascending, na_position="last")
    else:
        q = q.sort_values("rs_score", ascending=False)

    total_count = len(q)
    rs90_count = int((q["rs_score"] >= 90).sum())
    rs80_count = int((q["rs_score"] >= 80).sum())
    stage2_count = int(q["stage2"].sum())
    near_high_count = int((q["dist_52w_high"] >= -15.0).sum())

    kpis = {
        "total": total_count,
        "rs90_count": rs90_count,
        "rs80_count": rs80_count,
        "stage2_count": stage2_count,
        "near_high_count": near_high_count,
        "spy_1m": spy_1m,
        "spy_3m": spy_3m,
        "spy_1y": spy_1y,
    }

    all_sectors = sorted([s for s in df["sector"].dropna().unique() if s and s != "Unknown"])
    all_themes = sorted([t for t in df["theme"].dropna().unique() if t and t != "General"])

    # Cap to top 1500 for snappy UI rendering
    raw_stocks = q.head(1500).to_dict(orient="records")
    top_stocks = []
    for r in raw_stocks:
        row_obj = {
            k: (None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v)
            for k, v in r.items()
        }
        for c_col in ("contraction_score", "contraction_tier", "squeeze_bars", "accum_score", "is_buyout_pin"):
            row_obj.setdefault(c_col, None)
        top_stocks.append(row_obj)

    active_date_str = target_date if is_historical else (
        str(df["last_date"].iloc[0]) if "last_date" in df.columns and not df.empty else (
            str(df["date"].iloc[0].strftime("%Y-%m-%d")) if "date" in df.columns and not df.empty else ""
        )
    )

    return jsonify({
        "stocks": top_stocks,
        "total_count": total_count,
        "selected_date": active_date_str,
        "is_historical": is_historical,
        "kpis": kpis,
        "sectors": all_sectors,
        "themes": all_themes,
    })


@app.route("/api/chart")
def api_chart():
    sym = request.args.get("symbol", "").strip().upper()
    if not sym:
        return jsonify({"error": "Missing symbol"}), 400

    target_date = request.args.get("date", "").strip()
    cut_chart = request.args.get("cut_chart", "false").lower() == "true"
    is_historical = False

    df_full = datastore.load_bars(sym)
    if df_full is None or df_full.empty:
        return jsonify({"error": f"No bar data for {sym}"}), 404

    df = indicators.add_indicators(df_full)
    if target_date and target_date.lower() != "latest" and cut_chart:
        df = df.loc[:target_date]
        if df.empty:
            df = indicators.add_indicators(df_full)

    # Moving averages
    ema10_s = df["ema10"]
    ema20_s = df["ema20"]
    sma50_s = df["sma50"]
    sma200_s = df["sma200"] if "sma200" in df.columns else df["close"].rolling(200).mean()

    # Larsson Ribbon calculation
    try:
        larsson_fastest = int(request.args.get("larsson_fastest", "32"))
    except (ValueError, TypeError):
        larsson_fastest = 32
    larsson_fastest = max(2, min(100, larsson_fastest))

    if larsson_fastest == 32:
        larsson_spans = (32, 35, 50, 58)
    elif larsson_fastest <= 20:
        larsson_spans = (larsson_fastest, int(round(larsson_fastest * 1.5)),
                         int(round(larsson_fastest * 2.0)), int(round(larsson_fastest * 2.625)))
    else:
        larsson_spans = (larsson_fastest,
                         int(round(larsson_fastest * 35.0 / 32.0)),
                         int(round(larsson_fastest * 50.0 / 32.0)),
                         int(round(larsson_fastest * 58.0 / 32.0)))

    s1, s2, s3, s4 = larsson_spans
    e1 = scanner_core._pine_ema(df["close"], s1)
    e2 = scanner_core._pine_ema(df["close"], s2)
    e3 = scanner_core._pine_ema(df["close"], s3)
    e4 = scanner_core._pine_ema(df["close"], s4)

    bullish = (e1 >= e2) & (e2 >= e3) & (e3 >= e4)
    bearish = (e1 < e2) & (e2 < e3) & (e3 < e4)
    valid_l = e1.notna() & e2.notna() & e3.notna() & e4.notna()

    l_state = pd.Series("gray", index=df.index)
    l_state[valid_l & bullish] = "yellow"
    l_state[valid_l & bearish] = "blue"

    vol_sma20 = df["volume"].rolling(20).mean()

    # Relative Strength Line vs SPY calculation
    spy_bars = datastore.load_bars("SPY")
    rs_line_data = []
    if spy_bars is not None and not spy_bars.empty:
        idx_shared = df.index.intersection(spy_bars.index)
        if len(idx_shared) >= 20:
            sub_c = df.loc[idx_shared, "close"]
            spy_c = spy_bars.loc[idx_shared, "close"]
            raw_rs = (sub_c / spy_c)
            # Rebase to 100 at starting bar
            norm_rs = (raw_rs / raw_rs.iloc[0]) * 100.0
            rs_ma21 = norm_rs.ewm(span=21, adjust=False).mean()
            for t_idx in idx_shared:
                t_str = t_idx.strftime("%Y-%m-%d")
                rs_line_data.append({
                    "time": t_str,
                    "value": round(float(norm_rs.loc[t_idx]), 2),
                    "ma": round(float(rs_ma21.loc[t_idx]), 2),
                })

    bars = []
    volume = []
    vol_ma20_data = []
    ema10_data = []
    ema20_data = []
    sma50_data = []
    sma200_data = []
    larsson_data = []

    for i, (idx, r) in enumerate(df.iterrows()):
        t = idx.strftime("%Y-%m-%d")
        o, h, l, c = float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"])
        v = float(r["volume"]) if pd.notna(r["volume"]) else 0
        bars.append({"time": t, "open": o, "high": h, "low": l, "close": c})
        volume.append({
            "time": t,
            "value": v,
            "color": "rgba(16,185,129,0.55)" if c >= o else "rgba(239,68,68,0.55)",
        })

        if pd.notna(vol_sma20.iloc[i]):
            vol_ma20_data.append({"time": t, "value": round(float(vol_sma20.iloc[i]), 0)})
        if pd.notna(ema10_s.loc[idx]):
            ema10_data.append({"time": t, "value": round(float(ema10_s.loc[idx]), 2)})
        if pd.notna(ema20_s.loc[idx]):
            ema20_data.append({"time": t, "value": round(float(ema20_s.loc[idx]), 2)})
        if pd.notna(sma50_s.loc[idx]):
            sma50_data.append({"time": t, "value": round(float(sma50_s.loc[idx]), 2)})
        if pd.notna(sma200_s.loc[idx]):
            sma200_data.append({"time": t, "value": round(float(sma200_s.loc[idx]), 2)})

        f_val = round(float(e1.iloc[i]), 2) if pd.notna(e1.iloc[i]) else None
        s_val = round(float(e4.iloc[i]), 2) if pd.notna(e4.iloc[i]) else None
        larsson_data.append({
            "time": t,
            "fast": f_val,
            "slow": s_val,
            "value": f_val,
            "state": str(l_state.iloc[i]),
        })

    # Historical EPs for markers
    ep_df = get_ep_df()
    symbol_eps = []
    if not ep_df.empty:
        sym_matches = ep_df[ep_df["symbol"] == sym].sort_values("date")
        for _, ep_row in sym_matches.iterrows():
            symbol_eps.append({
                "date": str(ep_row["date"]),
                "gap_pct": round(float(ep_row.get("gap_pct", 0.0)), 1),
                "rvol": round(float(ep_row.get("rvol", 0.0)), 1),
                "close_pos": round(float(ep_row.get("close_pos", 0.5)), 2),
                "subtype": str(ep_row.get("subtype", "classic")),
            })

    # Stock info from RS dataset
    dataset = pd.DataFrame()
    if target_date and target_date.lower() != "latest":
        hist_df = build_rs_history.load_rs_history(target_date)
        if not hist_df.empty:
            is_historical = True
            dataset = hist_df
    if dataset.empty:
        dataset = get_df()

    stock_row = None
    if not dataset.empty:
        matches = dataset[dataset["symbol"] == sym]
        if not matches.empty:
            stock_row = {
                k: (None if (isinstance(v, float) and (math.isnan(v) or math.isinf(v))) else v)
                for k, v in matches.iloc[0].to_dict().items()
            }

    if not stock_row:
        # Fallback if not in precomputed table
        last_c = float(df["close"].iloc[-1])
        stock_row = {
            "symbol": sym,
            "name": NAMES_MAP.get(sym, sym),
            "rank": 0,
            "rs_score": 50,
            "close": round(last_c, 2),
            "ret_1d": 0.0,
            "ret_1w": 0.0,
            "ret_1m": 0.0,
            "ret_3m": 0.0,
            "ret_6m": 0.0,
            "ret_1y": 0.0,
            "alpha_1m": 0.0,
            "alpha_3m": 0.0,
            "alpha_1y": 0.0,
            "adr_pct": round(float(df["adr_pct"].iloc[-1]), 2) if "adr_pct" in df.columns else 3.0,
            "avg_vol_50": int(df["volume"].rolling(50).mean().iloc[-1]) if len(df) >= 50 else 100000,
            "dvol_m": round(float((df["close"] * df["volume"]).rolling(20).mean().iloc[-1]) / 1e6, 2) if len(df) >= 20 else 10.0,
            "hi_52w": round(float(df["high"].tail(252).max()), 2),
            "lo_52w": round(float(df["low"].tail(252).min()), 2),
            "dist_52w_high": round(float((last_c / df["high"].tail(252).max() - 1.0) * 100), 2),
            "above_10": bool(last_c >= ema10_s.iloc[-1]),
            "above_20": bool(last_c >= ema20_s.iloc[-1]),
            "above_50": bool(last_c >= sma50_s.iloc[-1]),
            "above_200": bool(last_c >= sma200_s.iloc[-1]),
            "stage2": bool(last_c >= ema10_s.iloc[-1] >= ema20_s.iloc[-1] >= sma50_s.iloc[-1] >= sma200_s.iloc[-1]),
            "sector": labels.sector(sym) or "Unknown",
            "theme": (labels.themes(sym) or ["General"])[0],
            "themes": ", ".join(labels.themes(sym) or ["General"]),
        }

    sec_name = str(stock_row.get("sector") or (labels.sector(sym) or "Unknown"))
    thms_list = labels.themes(sym) or []
    primary_thm = str(stock_row.get("theme") or (thms_list[0] if thms_list else "General"))

    # Thematic engine evaluation
    eng = thematic_engine.get_thematic_engine()
    thm_eval = eng.evaluate_symbol(sym) if eng else {}
    sec_info = thm_eval.get("sector_info", {})
    thm_info = thm_eval.get("theme_info", {})
    sec_m1 = float(sec_info.get("m1_pct")) if pd.notna(sec_info.get("m1_pct")) else None
    sec_m3 = float(sec_info.get("m3_pct")) if pd.notna(sec_info.get("m3_pct")) else None
    thm_m1 = float(thm_info.get("m1_pct")) if pd.notna(thm_info.get("m1_pct")) else None

    if (thm_m1 is not None and thm_m1 >= 70) or (sec_m1 is not None and sec_m1 >= 75):
        macro_diag = "Strong Institutional Tailwind"
        macro_desc = "Top decile institutional flow sponsorship. High probability of multi-quarter momentum continuation."
        macro_status = "tailwind"
    elif (thm_m1 is not None and thm_m1 <= 30) or (sec_m1 is not None and sec_m1 <= 25):
        macro_diag = "Institutional Drag / Headwind"
        macro_desc = "Lacking momentum sponsorship. High churn rate; institutional selling on strength."
        macro_status = "drag"
    else:
        macro_diag = "Market-In-Line Flow"
        macro_desc = "Sector and theme momentum moving in-line with broader market indices."
        macro_status = "neutral"

    # Find Top Sector and Theme Peers
    sec_peers = []
    thm_peers = []
    if not dataset.empty:
        if sec_name and sec_name != "Unknown":
            s_match = dataset[(dataset["sector"] == sec_name) & (dataset["symbol"] != sym)]
            sec_peers = s_match.sort_values("rs_score", ascending=False).head(5)[
                ["symbol", "name", "rs_score", "close", "ret_1m", "ret_3m"]
            ].to_dict(orient="records")

        if primary_thm and primary_thm != "General":
            t_match = dataset[(dataset["theme"] == primary_thm) & (dataset["symbol"] != sym)]
            thm_peers = t_match.sort_values("rs_score", ascending=False).head(5)[
                ["symbol", "name", "rs_score", "close", "ret_1m", "ret_3m"]
            ].to_dict(orient="records")

    sector_payload = {
        "name": sec_name,
        "m1_pctile": round(sec_m1, 1) if sec_m1 is not None else 50.0,
        "m3_pctile": round(sec_m3, 1) if sec_m3 is not None else 50.0,
        "w1_ret": sec_info.get("w1_ret"),
        "m1_ret": sec_info.get("m1_ret"),
        "m3_ret": sec_info.get("m3_ret"),
        "ytd_ret": sec_info.get("ytd_ret"),
        "member_count": sec_info.get("member_count", 0),
        "macro_diag": macro_diag,
        "macro_desc": macro_desc,
        "macro_status": macro_status,
        "peers": sec_peers,
    }

    theme_payload = {
        "name": primary_thm,
        "themes_str": stock_row.get("themes", primary_thm),
        "m1_pctile": round(thm_m1, 1) if thm_m1 is not None else 50.0,
        "w1_ret": thm_info.get("w1_ret"),
        "m1_ret": thm_info.get("m1_ret"),
        "m3_ret": thm_info.get("m3_ret"),
        "ytd_ret": thm_info.get("ytd_ret"),
        "member_count": thm_info.get("member_count", 0),
        "primary_archetype": thm_eval.get("primary_archetype", "Market Baseline"),
        "badge_type": thm_eval.get("badge_type", "neutral"),
        "composite_score": thm_eval.get("composite_score", 50.0),
        "peers": thm_peers,
    }

    # Fundamental Catalyst info if any EP occurred
    catalyst_dossier = None
    if symbol_eps:
        recent_ep = symbol_eps[-1]["date"]
        try:
            catalyst_dossier = ep_catalyst_enricher.get_catalyst_dossier(
                sym, recent_ep, sector=sec_name, theme=primary_thm
            )
        except Exception:
            pass

    contraction_payload = contraction_engine.compute_latest_contraction(df)
    overlays_payload = contraction_engine.compute_chart_overlays(df, window=len(bars))

    return jsonify({
        "symbol": sym,
        "bars": bars,
        "volume": volume,
        "vol_ma20": vol_ma20_data,
        "ema10": ema10_data,
        "ema20": ema20_data,
        "sma50": sma50_data,
        "sma200": sma200_data,
        "larsson": larsson_data,
        "larsson_spans": list(larsson_spans),
        "rs_line": rs_line_data,
        "eps": symbol_eps,
        "stock": stock_row,
        "sector": sector_payload,
        "theme": theme_payload,
        "catalyst": catalyst_dossier,
        "contraction": contraction_payload,
        "overlays": overlays_payload,
        "target_date": target_date if is_historical else None,
        "is_historical": is_historical,
        "cut_chart": cut_chart,
    })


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

    data = request.get_json(silent=True) or {}
    sym = data.get("symbol", "").upper().strip()
    drawings = data.get("drawings", [])
    if not sym:
        return jsonify({"ok": False, "error": "Missing symbol"}), 400

    file_path = ANNOTATIONS_DIR / f"{sym}.json"
    try:
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump({"symbol": sym, "drawings": drawings}, f, indent=2)
        return jsonify({"ok": True, "count": len(drawings)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/api/group_stocks")
def api_group_stocks():
    group = request.args.get("group", "").strip()
    kind = request.args.get("kind", "theme").strip()
    if not group:
        return jsonify({"error": "Missing group"}), 400
    eng = thematic_engine.get_thematic_engine()
    if not eng:
        return jsonify({"group": group, "stocks": []})
    return jsonify(eng.get_group_stocks(group, kind))


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Institutional Relative Strength (RS) Universe Explorer</title>
<script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
  :root {
    --bg: #0b0e14; --surface: #151922; --surface-2: #1e2533; --border: #232936;
    --text: #e2e8f0; --muted: #7b849b; --accent: #3b82f6;
    --green: #10b981; --red: #ef4444; --gold: #f59e0b; --purple: #a855f7; --cyan: #06b6d4;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
    font-size: 13px; height: 100vh; display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 8px 18px; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0;
  }
  .title { font-size: 15.5px; font-weight: 700; color: #fff; display: flex; align-items: center; gap: 8px; }
  .badge { background: #1e293b; color: var(--gold); border: 1px solid #334155; padding: 2px 7px; border-radius: 4px; font-size: 11px; }

  .reload-btn {
    background: #1e293b; color: #38bdf8; border: 1px solid #0284c7;
    padding: 5px 12px; border-radius: 6px; font-size: 11.5px; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease; display: flex; align-items: center; gap: 6px;
  }
  .reload-btn:hover { background: #0369a1; color: #fff; }

  /* KPI Cards */
  .kpi-row {
    display: flex; gap: 10px; padding: 7px 16px; background: #0f131c; border-bottom: 1px solid var(--border); flex-shrink: 0;
  }
  .kpi-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 6px;
    padding: 6px 12px; flex: 1; min-width: 110px; cursor: default;
  }
  .kpi-label { font-size: 10px; color: var(--muted); text-transform: uppercase; font-weight: 700; margin-bottom: 2px; }
  .kpi-val { font-size: 15px; font-weight: 700; color: #fff; }
  .kpi-sub { font-size: 10.5px; color: var(--muted); margin-top: 2px; }

  /* Toolbar */
  .toolbar {
    background: var(--surface); border-bottom: 1px solid var(--border); padding: 6px 16px;
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; font-size: 12px; flex-shrink: 0;
  }
  .filter-group { display: flex; align-items: center; gap: 5px; }
  .filter-group label { color: var(--muted); font-size: 10.5px; text-transform: uppercase; font-weight: 600; }
  select, input {
    background: #0f131a; color: #e2e8f0; border: 1px solid var(--border);
    padding: 4px 8px; border-radius: 4px; font-size: 12px; outline: none;
  }
  select:focus, input:focus { border-color: var(--accent); }

  .btn-filter-chip {
    background: #182030; color: #94a3b8; border: 1px solid #2a3449;
    padding: 3px 9px; border-radius: 12px; font-size: 11px; font-weight: 600; cursor: pointer;
    transition: all 0.15s ease;
  }
  .btn-filter-chip:hover { background: #232d42; color: #e2e8f0; border-color: #3b4968; }
  .btn-filter-chip.active {
    background: #2563eb; color: #fff; border-color: #60a5fa; box-shadow: 0 0 8px rgba(37,99,235,0.4);
  }

  /* 3-Pane Workspace */
  .workspace { display: flex; flex: 1; min-height: 0; overflow: hidden; position: relative; }

  /* Left Pane: Table */
  .table-pane { flex: 1.15; min-width: 460px; min-height: 0; overflow: auto; border-right: 1px solid var(--border); }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th {
    background: #11151f; color: var(--muted); font-weight: 600; text-align: right;
    padding: 7px 9px; border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 10;
    cursor: pointer; user-select: none;
  }
  th.tl { text-align: left; }
  td { padding: 6px 9px; border-bottom: 1px solid #1a202c; text-align: right; white-space: nowrap; }
  td.tl { text-align: left; }
  tr { cursor: pointer; transition: background 0.1s; }
  tr:hover { background: #1a2233; }
  tr.selected { background: #1e293b; outline: 1px solid var(--accent); }

  /* Center Pane: Full-Height Chart */
  .chart-pane { flex: 1.45; min-width: 480px; min-height: 0; display: flex; flex-direction: column; background: #0c0f16; border-right: 1px solid var(--border); position: relative; overflow: hidden; }

  .chart-header {
    background: #11151f; border-bottom: 1px solid var(--border);
    padding: 6px 14px; display: flex; justify-content: space-between; align-items: center; flex-shrink: 0;
    gap: 8px;
  }
  .chart-title-box {
    display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13.5px;
    min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; flex: 1; padding-right: 8px;
  }
  .chart-controls { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }

  .btn-chart-enlarge {
    background: #1e293b; color: #38bdf8; border: 1px solid #0284c7;
    padding: 3px 8px; border-radius: 4px; font-size: 11px; font-weight: 700;
    cursor: pointer; display: inline-flex; align-items: center; gap: 4px;
    transition: all 0.15s ease;
    white-space: nowrap;
    flex-shrink: 0;
  }
  .btn-chart-enlarge:hover { background: #0284c7; color: #fff; }
  .btn-chart-enlarge.active {
    background: #0284c7; color: #fff; border-color: #38bdf8;
    box-shadow: 0 0 8px rgba(56, 189, 248, 0.4);
  }

  .chart-enlarged-only-controls { display: none !important; }
  .workspace.fullscreen-chart-mode .chart-enlarged-only-controls {
    display: inline-flex !important;
    align-items: center;
    gap: 6px;
    flex-wrap: nowrap;
  }

  /* Settings Panel */
  .chart-settings-panel {
    position: absolute; top: 10px; right: 14px; z-index: 60;
    width: 290px; background: rgba(15, 23, 42, 0.95); border: 1px solid #334155;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.7); border-radius: 8px;
    backdrop-filter: blur(10px); overflow: hidden; display: flex; flex-direction: column;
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
  .settings-section { border-bottom: 1px solid #1e293b; padding-bottom: 8px; }
  .settings-section:last-child { border-bottom: none; padding-bottom: 0; }
  .settings-sec-title {
    font-size: 9.5px; font-weight: 800; color: #64748b; letter-spacing: 0.5px;
    margin-bottom: 6px; text-transform: uppercase;
  }
  .settings-row { display: flex; align-items: center; margin-bottom: 4px; }
  .settings-row:last-child { margin-bottom: 0; }
  .toggle-control { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; user-select: none; }

  /* Draw Toolbar */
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

  .chart-container-rel { flex: 1; min-height: 0; position: relative; width: 100%; overflow: hidden; }
  #chart_tv { width: 100%; height: 100%; min-height: 0; }
  #draw_canvas {
    position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none; z-index: 6;
  }
  #larsson_ribbon_svg {
    position: absolute; top: 0; left: 0; width: 100%; height: 100%;
    pointer-events: none; z-index: 4;
  }

  .chart-hud {
    position: absolute; top: 10px; left: 14px; z-index: 20;
    background: rgba(15, 23, 42, 0.9); backdrop-filter: blur(8px);
    border: 1px solid #334155; border-radius: 6px; padding: 4px 10px;
    font-size: 11.5px; color: #e2e8f0; pointer-events: none; display: flex; gap: 12px;
  }

  /* Right Pane: Dossier */
  .dossier-pane {
    flex: 0 0 390px; width: 390px; max-width: 440px; overflow-y: auto;
    background: var(--surface); padding: 14px; display: flex; flex-direction: column; gap: 12px;
  }
  .dossier-card {
    background: #0f131c; border: 1px solid var(--border); border-radius: 6px;
    padding: 12px; display: flex; flex-direction: column; gap: 8px;
  }
  .dossier-title {
    font-size: 11.5px; font-weight: 700; color: var(--gold); text-transform: uppercase;
    display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid #1a2233; padding-bottom: 4px;
  }
  .dossier-row { display: flex; justify-content: space-between; align-items: center; font-size: 12px; }
  .dossier-label { color: var(--muted); }
  .dossier-val { font-weight: 600; color: #f8fafc; }

  /* RS Badges */
  .pill-rs-elite { background: rgba(16, 185, 129, 0.25); color: #34d399; border: 1px solid #059669; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 800; }
  .pill-rs-leader { background: rgba(6, 182, 212, 0.2); color: #22d3ee; border: 1px solid #0891b2; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 800; }
  .pill-rs-mid { background: rgba(245, 158, 11, 0.2); color: #fbbf24; border: 1px solid #d97706; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 800; }
  .pill-rs-lag { background: rgba(239, 68, 68, 0.15); color: #f87171; border: 1px solid #dc2626; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 700; }

  /* Fullscreen Mode */
  .workspace.fullscreen-chart-mode {
    position: fixed !important;
    inset: 0 !important;
    z-index: 9999 !important;
    width: 100vw !important;
    height: 100vh !important;
    background: #0b0e14 !important;
    overflow: hidden !important;
  }
  .workspace.fullscreen-chart-mode .table-pane { display: none !important; }
  .workspace.fullscreen-chart-mode .chart-pane {
    flex: 1 !important;
    min-width: 0 !important;
    height: 100vh !important;
    border-right: 1px solid var(--border) !important;
    position: relative !important;
  }
  .workspace.fullscreen-chart-mode .dossier-pane {
    flex: 0 0 420px !important;
    width: 420px !important;
    max-width: 460px !important;
    height: 100vh !important;
    overflow-y: auto !important;
  }

  /* 52w Range Bar */
  .range-bar-box {
    width: 100%; height: 8px; background: #1e293b; border-radius: 4px; position: relative; margin: 6px 0;
  }
  .range-bar-fill {
    height: 100%; background: linear-gradient(90deg, #3b82f6, #10b981); border-radius: 4px;
  }
  .range-bar-thumb {
    position: absolute; top: -3px; width: 6px; height: 14px; background: #fff; border-radius: 2px;
    box-shadow: 0 0 6px rgba(255,255,255,0.8); transform: translateX(-50%);
  }

  /* Peer Chips */
  .peer-item {
    display: flex; justify-content: space-between; align-items: center;
    padding: 4px 6px; background: #151d2c; border: 1px solid #243046; border-radius: 4px;
    cursor: pointer; transition: all 0.12s ease;
  }
  .peer-item:hover { background: #1e2b42; border-color: #38bdf8; }

  /* Modal Chooser */
  .modal-overlay {
    position: fixed; inset: 0; background: rgba(0,0,0,0.7); z-index: 10000;
    display: flex; align-items: center; justify-content: center; backdrop-filter: blur(4px);
  }
  .modal-card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 8px;
    width: 580px; max-height: 80vh; display: flex; flex-direction: column; overflow: hidden;
    box-shadow: 0 10px 40px rgba(0,0,0,0.8);
  }
  .modal-header {
    padding: 10px 14px; background: #11151f; border-bottom: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center;
  }
  .modal-body { padding: 12px; overflow-y: auto; flex: 1; }
</style>
</head>
<body>

<header>
  <div class="title">
    <span>Institutional Relative Strength (RS) Explorer</span>
    <span class="badge">Port 8786</span>
    <span class="badge" style="color:#38bdf8; border-color:#0284c7;">IBD 1-99 System</span>
  </div>

  <!-- Historical Session Navigation Bar -->
  <div style="display:flex; align-items:center; gap:8px; background:#11151f; padding:4px 10px; border-radius:6px; border:1px solid var(--border);">
    <span style="font-size:11px; color:#94a3b8; font-weight:600; text-transform:uppercase; letter-spacing:0.5px;">Session:</span>
    <button class="btn-filter-chip" onclick="stepDate(-1)" title="Previous Trading Day" style="padding:2px 8px;">◀</button>
    <input type="date" id="historical_date_picker" onchange="onDatePicked(this.value)" style="background:#0c0f16; color:#e2e8f0; border:1px solid #334155; border-radius:4px; padding:3px 7px; font-size:12px; font-family:monospace; cursor:pointer;">
    <button class="btn-filter-chip" onclick="stepDate(1)" title="Next Trading Day" style="padding:2px 8px;">▶</button>
    <button class="btn-filter-chip active" id="btn_latest_date" onclick="setLatestDate()" style="padding:2px 8px;">Latest</button>
    <span id="date_mode_badge" class="badge" style="background:#065f46; color:#34d399; font-weight:700;">LIVE SESSION</span>
  </div>

  <div style="display:flex; align-items:center; gap:10px;">
    <button class="reload-btn" onclick="recomputeRS()" title="Re-scan and recalculate RS for all tickers in universe">
      <span>🔄</span> Recalculate RS
    </button>
  </div>
</header>

<!-- KPI Summary Row -->
<div class="kpi-row">
  <div class="kpi-card">
    <div class="kpi-label">Active Stocks</div>
    <div class="kpi-val" id="kpi_total">0</div>
    <div class="kpi-sub">In Universe</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">RS 90+ Leaders</div>
    <div class="kpi-val" id="kpi_rs90" style="color:var(--green);">0</div>
    <div class="kpi-sub">Top Decile (IBD Elite)</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Stage 2 Bullish Stack</div>
    <div class="kpi-val" id="kpi_stage2" style="color:var(--cyan);">0</div>
    <div class="kpi-sub">C > 10 > 20 > 50 > 200</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">Near 52W High (≤15%)</div>
    <div class="kpi-val" id="kpi_near_high" style="color:var(--gold);">0</div>
    <div class="kpi-sub">Institutional Leadership</div>
  </div>
  <div class="kpi-card">
    <div class="kpi-label">SPY Benchmark</div>
    <div class="kpi-val" id="kpi_spy_bench" style="font-size:12.5px;">1M: 0.0% • 3M: 0.0%</div>
    <div class="kpi-sub" id="kpi_spy_sub">1Y: 0.0%</div>
  </div>
</div>

<!-- Filter Toolbar -->
<div class="toolbar">
  <div class="filter-group">
    <label>Search:</label>
    <input type="text" id="filter_search" placeholder="Ticker or Name..." oninput="onFilterChange()" style="width:130px;">
  </div>
  <div class="filter-group">
    <label>Universe:</label>
    <select id="filter_universe" onchange="onFilterChange()">
      <option value="common" selected>Common Stocks</option>
      <option value="etf">ETFs Only</option>
      <option value="all">All Securities</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Min RS:</label>
    <div style="display:flex; gap:4px;">
      <button class="btn-filter-chip active" id="chip_rs_all" onclick="setRSChip('')">All</button>
      <button class="btn-filter-chip" id="chip_rs_70" onclick="setRSChip('70')">70+</button>
      <button class="btn-filter-chip" id="chip_rs_80" onclick="setRSChip('80')">80+</button>
      <button class="btn-filter-chip" id="chip_rs_90" onclick="setRSChip('90')">90+</button>
      <button class="btn-filter-chip" id="chip_rs_95" onclick="setRSChip('95')">95+</button>
    </div>
  </div>
  <div class="filter-group">
    <label>Liquidity:</label>
    <select id="filter_dvol" onchange="onFilterChange()">
      <option value="" selected>All $Vol</option>
      <option value="5">$5M+ / day</option>
      <option value="20">$20M+ / day</option>
      <option value="50">$50M+ / day</option>
      <option value="100">$100M+ / day</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Trend:</label>
    <select id="filter_trend" onchange="onFilterChange()">
      <option value="all" selected>All Postures</option>
      <option value="stage2">Stage 2 Bullish Stack</option>
      <option value="above_50">Above 50 SMA</option>
      <option value="above_200">Above 200 SMA</option>
      <option value="near_high">Within 15% 52W High</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Sector:</label>
    <select id="filter_sector" onchange="onFilterChange()" style="max-width:140px;">
      <option value="all">All Sectors</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Theme:</label>
    <select id="filter_theme" onchange="onFilterChange()" style="max-width:140px;">
      <option value="all">All Themes</option>
    </select>
  </div>
  <div class="filter-group">
    <label>Coil:</label>
    <select id="filter_coil" onchange="onFilterChange()">
      <option value="all" selected>All Coils</option>
      <option value="coil_a_plus">Coil A+ (≥80)</option>
      <option value="coiling_plus">Coiling (≥65)</option>
      <option value="tightening_plus">Tightening (≥50)</option>
      <option value="in_squeeze">TTM Squeeze</option>
      <option value="exclude_pinned">Exclude Pinned</option>
    </select>
    <input type="number" id="filter_min_coil" min="0" max="100" step="5" placeholder="Min" title="Min Contraction Score (0-100)" style="width:58px;" onchange="onFilterChange()">
  </div>
  <div class="filter-group">
    <label>Accum:</label>
    <input type="number" id="filter_min_accum" min="0" max="100" step="5" placeholder="Min Acc" title="Min Accumulation Score (0-100)" style="width:66px;" onchange="onFilterChange()">
  </div>
  <div style="margin-left:auto; display:flex; align-items:center; gap:6px;">
    <button class="btn-filter-chip" onclick="openTradingViewExportModal()" title="Export top N symbols to TradingView Watchlist" style="background:#1e293b; color:#38bdf8; border-color:#0284c7; font-weight:600; padding:4px 10px; display:flex; align-items:center; gap:5px;">
      <span>📺</span> Export to TradingView
    </button>
  </div>
</div>

<!-- 3-Pane Workspace -->
<div class="workspace" id="main_workspace">

  <!-- Left Pane: Stock Table -->
  <div class="table-pane">
    <table>
      <thead>
        <tr>
          <th onclick="changeSort('rank')" style="width:36px;">#</th>
          <th class="tl" onclick="changeSort('symbol')">Symbol</th>
          <th class="tl" onclick="changeSort('name')">Name</th>
          <th onclick="changeSort('rs_score')">RS</th>
          <th onclick="changeSort('contraction_score')" title="Long-Horizon Contraction Score (0-100)">Coil</th>
          <th onclick="changeSort('accum_score')" title="Institutional Accumulation Score (0-100)">Accum</th>
          <th onclick="changeSort('close')">Price</th>
          <th onclick="changeSort('ret_1d')">1D %</th>
          <th onclick="changeSort('ret_1w')">1W %</th>
          <th onclick="changeSort('ret_1m')">1M %</th>
          <th onclick="changeSort('ret_3m')">3M %</th>
          <th onclick="changeSort('ret_1y')">1Y %</th>
          <th onclick="changeSort('adr_pct')">ADR%</th>
          <th onclick="changeSort('dvol_m')">$Vol(M)</th>
          <th class="tl" onclick="changeSort('sector')">Sector</th>
          <th class="tl" onclick="changeSort('theme')">Theme</th>
        </tr>
      </thead>
      <tbody id="stocks_table_body"></tbody>
    </table>
  </div>

  <!-- Center Pane: Chart -->
  <div class="chart-pane">
    <div class="chart-header">
      <div class="chart-title-box">
        <span id="chart_symbol" style="color:#fff; font-size:15px;">NVDA</span>
        <span id="chart_name" style="color:var(--muted); font-size:12px; font-weight:normal;">NVIDIA Corp</span>
        <span id="chart_rs_pill" class="pill-rs-elite">RS 99</span>
        <span id="chart_stage2_badge" class="badge" style="color:var(--cyan); border-color:#0891b2; font-size:10px;">STAGE 2</span>
      </div>
      <div class="chart-controls">
        <div class="chart-enlarged-only-controls">
          <button id="btn_enlarged_stock_list" class="btn-chart-enlarge" onclick="openStockPickerModal()">
            📋 Choose Stock (<span id="lbl_enlarged_stock_count">0</span>)
          </button>
          <button class="btn-chart-enlarge" onclick="stepStock(-1)">◀ Prev</button>
          <button class="btn-chart-enlarge" onclick="stepStock(1)">Next ▶</button>
        </div>
        <label class="btn-chart-enlarge" style="cursor:pointer;" title="Overlay BB(20,2σ) & KC(20,1.5 ATR20)"><input type="checkbox" id="cfg_bb_kc" onchange="updateVisibility()" style="accent-color:#22d3ee;"> BB/KC Squeeze</label>
        <label class="btn-chart-enlarge" style="cursor:pointer;" title="Overlay causal 35-bar TrendLab OLS envelope"><input type="checkbox" id="cfg_ols_env" onchange="updateVisibility()" style="accent-color:#a855f7;"> OLS Envelope</label>
        <button id="btn_toggle_cut_chart" class="btn-chart-enlarge" onclick="toggleCutChart()" title="Toggle cutting chart at historical date (zero lookahead replay)">✂️ Full Chart</button>
        <button id="btn_chart_settings" class="btn-chart-enlarge" onclick="toggleSettingsPanel()">⚙️ Settings</button>
        <button id="btn_toggle_draw" class="btn-chart-enlarge" onclick="toggleDrawToolbar()">✏️ Tools</button>
        <button class="btn-chart-enlarge" onclick="resetChart()">⟲ Reset</button>
        <button id="btn_chart_fullscreen" class="btn-chart-enlarge" onclick="toggleFullscreen()">⛶ Enlarge</button>
      </div>
    </div>

    <!-- Floating Draw Toolbar -->
    <div class="chart-draw-toolbar" id="chart_draw_toolbar" style="display:none;">
      <button class="draw-btn active" id="btn_tool_cursor" onclick="setDrawTool('cursor')">👆 Pan</button>
      <button class="draw-btn" id="btn_tool_line" onclick="setDrawTool('line')">📏 Line</button>
      <button class="draw-btn" id="btn_tool_hline" onclick="setDrawTool('hline')">━ H-Line</button>
      <button class="draw-btn" id="btn_tool_measure" onclick="setDrawTool('measure')">📐 %Δ</button>
      <button class="draw-btn draw-btn-danger" onclick="clearDrawings()">🗑️ Clear</button>
    </div>

    <!-- Chart Settings Floating Panel -->
    <div class="chart-settings-panel" id="chart_settings_panel" style="display:none;">
      <div class="settings-panel-header">
        <span style="font-weight:700; color:#e2e8f0; font-size:12px;">Chart Display Settings</span>
        <button class="panel-close-btn" onclick="toggleSettingsPanel()">✕</button>
      </div>
      <div class="settings-panel-body">
        <div class="settings-section">
          <div class="settings-sec-title">Moving Averages</div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_ema10" checked onchange="updateVisibility()"><span style="color:#38bdf8;">EMA 10 (Cyan)</span></label></div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_ema20" checked onchange="updateVisibility()"><span style="color:#eab308;">EMA 20 (Gold)</span></label></div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_sma50" checked onchange="updateVisibility()"><span style="color:#ef4444;">SMA 50 (Red)</span></label></div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_sma200" checked onchange="updateVisibility()"><span style="color:#64748b;">SMA 200 (Gray)</span></label></div>
        </div>
        <div class="settings-section">
          <div class="settings-sec-title">Relative Strength (RS) Line</div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_rs_line" checked onchange="updateVisibility()"><span style="color:#a855f7;">RS Line vs SPY + 21 EMA</span></label></div>
        </div>
        <div class="settings-section">
          <div class="settings-sec-title">Larsson Line Ribbon</div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_larsson" checked onchange="updateVisibility()"><span>Larsson Ribbon (Bullish yellow / Bearish blue)</span></label></div>
          <div style="display:flex; align-items:center; gap:6px; margin-top:6px;">
            <span style="color:var(--muted); font-size:11px;">Fastest Span:</span>
            <input type="number" id="cfg_larsson_fastest" value="32" min="5" max="100" style="width:55px;" onchange="onLarssonSpanChange()">
          </div>
        </div>
        <div class="settings-section">
          <div class="settings-sec-title">Markers & Volume</div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_volume" checked onchange="updateVisibility()"><span>Volume Histogram + 20-MA</span></label></div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_ep_markers" checked onchange="updateVisibility()"><span>EP Historical Catalyst Markers</span></label></div>
          <div class="settings-row"><label class="toggle-control"><input type="checkbox" id="cfg_cut_chart" onchange="toggleCutChart()"><span style="color:#c084fc;">Cut Chart at Replay Date (Zero Lookahead)</span></label></div>
        </div>
      </div>
    </div>

    <!-- Chart Rel Container -->
    <div class="chart-container-rel">
      <div id="chart_tv"></div>
      <svg id="larsson_ribbon_svg"></svg>
      <canvas id="draw_canvas"></canvas>
      <div class="chart-hud" id="chart_hud" style="display:none;"></div>
    </div>
  </div>

  <!-- Right Pane: Comprehensive Dossier -->
  <div class="dossier-pane" id="dossier_pane">

    <!-- Card 1: Stock RS & Technical Posture -->
    <div class="dossier-card">
      <div class="dossier-title">
        <span>Stock RS Profile</span>
        <span id="dos_rank" class="badge">#1</span>
      </div>
      <div style="display:flex; align-items:baseline; justify-content:space-between; margin-top:2px;">
        <div>
          <span id="dos_sym" style="font-size:18px; font-weight:800; color:#fff;">NVDA</span>
          <div id="dos_company_name" style="font-size:11px; color:var(--muted);">NVIDIA Corporation</div>
        </div>
        <div style="text-align:right;">
          <span id="dos_price" style="font-size:18px; font-weight:800; color:#fff;">$0.00</span>
          <div id="dos_chg_1d" style="font-size:11px; font-weight:700;">+0.0%</div>
        </div>
      </div>

      <!-- 52w Range -->
      <div style="margin-top:4px;">
        <div style="display:flex; justify-content:space-between; font-size:10.5px; color:var(--muted);">
          <span>52W Lo: <strong id="dos_lo52">$0.00</strong></span>
          <span id="dos_dist_hi" style="color:#38bdf8;">0.0% off High</span>
          <span>52W Hi: <strong id="dos_hi52">$0.00</strong></span>
        </div>
        <div class="range-bar-box">
          <div class="range-bar-fill" id="dos_range_fill" style="width:50%;"></div>
          <div class="range-bar-thumb" id="dos_range_thumb" style="left:50%;"></div>
        </div>
      </div>

      <!-- Returns & Alpha vs SPY Table -->
      <table style="margin-top:6px; font-size:11px;">
        <thead>
          <tr style="background:#111827;">
            <th class="tl" style="padding:3px 6px;">Horizon</th>
            <th style="padding:3px 6px;">Stock Return</th>
            <th style="padding:3px 6px;">SPY Return</th>
            <th style="padding:3px 6px;">Alpha Spread</th>
          </tr>
        </thead>
        <tbody id="dos_returns_body"></tbody>
      </table>

      <!-- Volatility & Alignment -->
      <div style="display:flex; flex-direction:column; gap:4px; margin-top:4px;">
        <div class="dossier-row">
          <span class="dossier-label">20D ADR:</span>
          <span class="dossier-val" id="dos_adr">0.0%</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">20D Dollar Volume:</span>
          <span class="dossier-val" id="dos_dvol">$0.0M / day</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">Trend Alignment:</span>
          <span class="dossier-val" id="dos_alignment">Stage 2 Bullish</span>
        </div>
      </div>
    </div>

    <!-- Card 1B: Volatility Contraction & Coiling -->
    <div class="dossier-card" id="dos_contraction_card">
      <div class="dossier-title">
        <span>Volatility Contraction</span>
        <span id="dos_coil_tier" class="badge" style="color:#94a3b8;">Loose</span>
      </div>
      <div style="display:flex; align-items:baseline; justify-content:space-between; margin-bottom:2px;">
        <span class="dossier-label">Coil Score (S_LH_Ridge):</span>
        <span id="dos_coil_score" style="font-size:16px; font-weight:800; color:#cbd5e1; font-family:monospace;">—</span>
      </div>
      <div style="display:flex; flex-direction:column; gap:4px;">
        <div class="dossier-row">
          <span class="dossier-label">BBW 6M Pct:</span>
          <span class="dossier-val" id="dos_bbw_pct">—</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">VPR 1Y Pct (Yang-Zhang):</span>
          <span class="dossier-val" id="dos_vpr_pct">—</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">TTM Squeeze Bars:</span>
          <span class="dossier-val" id="dos_sqz_bars">—</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">Vol Dry-Up 60d Pct:</span>
          <span class="dossier-val" id="dos_vol_pct">—</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">OLS Env Width Ratio:</span>
          <span class="dossier-val" id="dos_ols_env">—</span>
        </div>
        <div class="dossier-row">
          <span class="dossier-label">Accumulation Score:</span>
          <span class="dossier-val" id="dos_accum_score">—</span>
        </div>
      </div>
    </div>

    <!-- Card 2: Sector Context & Institutional Flow -->
    <div class="dossier-card">
      <div class="dossier-title">
        <span>Sector Context</span>
        <span id="dos_sec_badge" class="badge" style="color:#38bdf8;">Leading</span>
      </div>
      <div style="font-size:13.5px; font-weight:700; color:#fff;" id="dos_sector_name">Technology</div>
      <div style="font-size:11px; color:var(--muted);" id="dos_sector_diag">Strong Institutional Tailwind</div>

      <div style="display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:6px; text-align:center; margin-top:4px;">
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">1W</div>
          <div style="font-weight:700;" id="dos_sec_1w">0.0%</div>
        </div>
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">1M (Pct)</div>
          <div style="font-weight:700;" id="dos_sec_1m">50th</div>
        </div>
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">3M (Pct)</div>
          <div style="font-weight:700;" id="dos_sec_3m">50th</div>
        </div>
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">YTD</div>
          <div style="font-weight:700;" id="dos_sec_ytd">0.0%</div>
        </div>
      </div>

      <div style="font-size:10.5px; font-weight:700; color:var(--muted); text-transform:uppercase; margin-top:6px;">Top Sector RS Leaders:</div>
      <div id="dos_sector_peers" style="display:flex; flex-direction:column; gap:4px;"></div>
    </div>

    <!-- Card 3: Theme Context & Momentum Archetype -->
    <div class="dossier-card">
      <div class="dossier-title">
        <span>Thematic Momentum</span>
        <span id="dos_thm_badge" class="badge" style="color:var(--gold);">Surge</span>
      </div>
      <div style="font-size:13.5px; font-weight:700; color:#fff;" id="dos_theme_name">Artificial Intelligence</div>
      <div style="font-size:11px; color:var(--muted);" id="dos_theme_archetype">Multi-TF Power Cluster</div>

      <div style="display:grid; grid-template-columns:1fr 1fr 1fr 1fr; gap:6px; text-align:center; margin-top:4px;">
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">1W</div>
          <div style="font-weight:700;" id="dos_thm_1w">0.0%</div>
        </div>
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">1M (Pct)</div>
          <div style="font-weight:700;" id="dos_thm_1m">50th</div>
        </div>
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">3M</div>
          <div style="font-weight:700;" id="dos_thm_3m">0.0%</div>
        </div>
        <div style="background:#131a26; padding:4px; border-radius:4px;">
          <div style="font-size:9.5px; color:var(--muted);">Score</div>
          <div style="font-weight:700; color:var(--cyan);" id="dos_thm_score">50.0</div>
        </div>
      </div>

      <div style="font-size:10.5px; font-weight:700; color:var(--muted); text-transform:uppercase; margin-top:6px;">Top Theme RS Leaders:</div>
      <div id="dos_theme_peers" style="display:flex; flex-direction:column; gap:4px;"></div>
    </div>

    <!-- Card 4: Historical EP Catalysts (if any) -->
    <div class="dossier-card" id="dos_ep_card" style="display:none;">
      <div class="dossier-title">
        <span>Historical EP Catalysts</span>
        <span class="badge" style="color:var(--green); border-color:#059669;">Episodic Pivot</span>
      </div>
      <div id="dos_ep_content" style="font-size:11.5px; display:flex; flex-direction:column; gap:6px;"></div>
    </div>

  </div>
</div>

<!-- Stock Picker Modal for Enlarged Mode -->
<div class="modal-overlay" id="stock_picker_modal" style="display:none;" onclick="closeStockPickerModal(event)">
  <div class="modal-card" onclick="event.stopPropagation()">
    <div class="modal-header">
      <span style="font-weight:700; color:#fff; font-size:13px;">Choose Stock (<span id="modal_stock_count">0</span> filtered)</span>
      <button class="panel-close-btn" onclick="document.getElementById('stock_picker_modal').style.display='none'">✕</button>
    </div>
    <div style="padding:8px 12px; background:#0f131a; border-bottom:1px solid var(--border);">
      <input type="text" id="modal_search" placeholder="Type to filter..." style="width:100%;" oninput="renderModalStocks()">
    </div>
    <div class="modal-body" id="modal_stock_list"></div>
  </div>
</div>

<!-- TradingView Watchlist Export Modal -->
<div class="modal-overlay" id="tv_export_modal" style="display:none;" onclick="closeTVExportModal(event)">
  <div class="modal-card" style="max-width:540px; width:90%;" onclick="event.stopPropagation()">
    <div class="modal-header">
      <div style="display:flex; align-items:center; gap:8px;">
        <span style="font-size:16px;">📺</span>
        <span style="font-weight:700; color:#fff; font-size:13px;">Export to TradingView Watchlist</span>
      </div>
      <button class="panel-close-btn" onclick="document.getElementById('tv_export_modal').style.display='none'">✕</button>
    </div>
    <div class="modal-body" style="display:flex; flex-direction:column; gap:12px;">

      <!-- Top N Controls -->
      <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px;">
        <div style="display:flex; align-items:center; gap:6px;">
          <label style="font-size:12px; font-weight:600; color:#cbd5e1;">Top Names:</label>
          <input type="number" id="tv_export_n" min="1" max="1500" value="30" oninput="updateTVExportPreview()" style="width:65px; background:#0c0f16; border:1px solid #334155; color:#fff; padding:4px 8px; border-radius:4px; font-size:12px; font-family:monospace;">
        </div>
        <div style="display:flex; gap:4px;">
          <button class="btn-filter-chip active" id="btn_chip_tv_30" onclick="setTVExportN(30)">Top 30</button>
          <button class="btn-filter-chip" id="btn_chip_tv_50" onclick="setTVExportN(50)">Top 50</button>
          <button class="btn-filter-chip" id="btn_chip_tv_100" onclick="setTVExportN(100)">Top 100</button>
          <button class="btn-filter-chip" id="btn_chip_tv_all" onclick="setTVExportN(filteredStocks.length)">All (<span id="tv_export_all_count">0</span>)</button>
        </div>
      </div>

      <!-- Format options & summary -->
      <div style="display:flex; align-items:center; justify-content:space-between; font-size:11.5px; color:#94a3b8; background:#0f131a; padding:6px 10px; border-radius:4px; border:1px solid #1e293b;">
        <span id="tv_export_stats_lbl">Selected 30 symbols from current view</span>
        <div style="display:flex; gap:10px;">
          <label style="display:flex; align-items:center; gap:4px; cursor:pointer;">
            <input type="radio" name="tv_format" value="comma" checked onchange="updateTVExportPreview()"> Comma-separated
          </label>
          <label style="display:flex; align-items:center; gap:4px; cursor:pointer;">
            <input type="radio" name="tv_format" value="newline" onchange="updateTVExportPreview()"> One per line
          </label>
        </div>
      </div>

      <!-- Preview Textarea -->
      <textarea id="tv_export_preview" readonly rows="6" style="width:100%; background:#0c0f16; border:1px solid #334155; color:#38bdf8; font-family:monospace; font-size:12px; padding:8px; border-radius:4px; resize:vertical; outline:none;" onclick="this.select()"></textarea>

      <!-- Action Buttons -->
      <div style="display:flex; justify-content:space-between; align-items:center; margin-top:4px;">
        <div style="font-size:11px; color:#64748b;">
          💡 Tip: Click copy, then in TradingView press <kbd style="background:#1e293b; padding:1px 4px; border-radius:3px; color:#94a3b8;">Ctrl+V</kbd> inside your watchlist
        </div>
        <div style="display:flex; gap:8px;">
          <button id="btn_copy_tv" class="reload-btn" onclick="copyTVExportToClipboard()" style="padding:6px 14px; font-weight:700;">
            <span id="lbl_copy_tv">📋 Copy to Clipboard</span>
          </button>
          <button class="reload-btn" onclick="downloadTVExportFile()" style="padding:6px 14px; background:#1e293b; color:#38bdf8; border-color:#0284c7;">
            <span>💾</span> Download .txt
          </button>
        </div>
      </div>

    </div>
  </div>
</div>

<script>
let allStocks = [];
let filteredStocks = [];
let currentStock = null;
let currentChartData = null;
let selectedMinRS = '';
let currentSortBy = 'rs_score';
let currentSortDir = 'desc';

// Historical Date Replay State
let availableDates = [];
let currentDate = '';
let cutChart = false;

function loadAvailableDates() {
  fetch('/api/dates')
    .then(r => r.json())
    .then(d => {
      availableDates = d.dates || [];
      const picker = document.getElementById('historical_date_picker');
      if (availableDates.length > 0 && picker) {
        picker.min = availableDates[0];
        picker.max = availableDates[availableDates.length - 1];
        if (!currentDate) {
          picker.value = availableDates[availableDates.length - 1];
        }
      }
    })
    .catch(e => console.error('Failed to load dates:', e));
}

function onDatePicked(val) {
  if (!val) return;
  currentDate = val;
  updateDateUI();
  loadStocks();
}

function setLatestDate() {
  currentDate = '';
  const picker = document.getElementById('historical_date_picker');
  if (availableDates.length > 0 && picker) {
    picker.value = availableDates[availableDates.length - 1];
  }
  updateDateUI();
  loadStocks();
}

function stepDate(delta) {
  if (!availableDates || availableDates.length === 0) return;
  let cur = currentDate || availableDates[availableDates.length - 1];
  let idx = availableDates.indexOf(cur);
  if (idx === -1) {
    idx = availableDates.length - 1;
  }
  let newIdx = idx + delta;
  if (newIdx >= 0 && newIdx < availableDates.length) {
    if (newIdx === availableDates.length - 1 && !currentDate) {
      return;
    }
    currentDate = availableDates[newIdx];
    const picker = document.getElementById('historical_date_picker');
    if (picker) picker.value = currentDate;
    updateDateUI();
    loadStocks();
  }
}

function updateDateUI() {
  const badge = document.getElementById('date_mode_badge');
  const btnLatest = document.getElementById('btn_latest_date');
  if (!currentDate || (availableDates.length > 0 && currentDate === availableDates[availableDates.length - 1])) {
    if (badge) {
      badge.textContent = 'LIVE SESSION';
      badge.style.background = '#065f46';
      badge.style.color = '#34d399';
    }
    if (btnLatest) btnLatest.classList.add('active');
  } else {
    if (badge) {
      badge.textContent = `REPLAY: ${currentDate}`;
      badge.style.background = '#854d0e';
      badge.style.color = '#fde047';
    }
    if (btnLatest) btnLatest.classList.remove('active');
  }
}

function toggleCutChart() {
  cutChart = !cutChart;
  const btn = document.getElementById('btn_toggle_cut_chart');
  const chk = document.getElementById('cfg_cut_chart');
  if (btn) {
    btn.textContent = cutChart ? '✂️ Cut at Date: ON' : '✂️ Full Chart';
    btn.style.color = cutChart ? '#c084fc' : '#94a3b8';
  }
  if (chk) chk.checked = cutChart;
  if (currentStock) {
    selectStock(currentStock.symbol);
  }
}

// Chart globals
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
let larssonFastSeries = null;
let larssonSlowSeries = null;

// Drawing globals
let drawTool = 'cursor';
let drawings = [];
let currentDrawing = null;
let isDrawing = false;

// API calls
function loadStocks() {
  const uType = document.getElementById('filter_universe').value;
  const search = document.getElementById('filter_search').value.trim();
  const dvol = document.getElementById('filter_dvol').value;
  const trend = document.getElementById('filter_trend').value;
  const sec = document.getElementById('filter_sector').value;
  const thm = document.getElementById('filter_theme').value;
  const coilTier = document.getElementById('filter_coil')?.value || 'all';
  const minCoil = document.getElementById('filter_min_coil')?.value || '';
  const minAccum = document.getElementById('filter_min_accum')?.value || '';

  let url = `/api/stocks?universe_type=${encodeURIComponent(uType)}` +
    `&min_rs=${encodeURIComponent(selectedMinRS)}` +
    `&min_dvol=${encodeURIComponent(dvol)}` +
    `&trend=${encodeURIComponent(trend)}` +
    `&sector=${encodeURIComponent(sec)}` +
    `&theme=${encodeURIComponent(thm)}` +
    `&coil_tier=${encodeURIComponent(coilTier)}` +
    `&min_coil=${encodeURIComponent(minCoil)}` +
    `&min_accum=${encodeURIComponent(minAccum)}` +
    `&search=${encodeURIComponent(search)}` +
    `&sort_by=${encodeURIComponent(currentSortBy)}` +
    `&sort_dir=${encodeURIComponent(currentSortDir)}`;

  if (currentDate) {
    url += `&date=${encodeURIComponent(currentDate)}`;
  }

  fetch(url)
    .then(r => r.json())
    .then(data => {
      filteredStocks = data.stocks || [];
      updateKPIs(data.kpis);
      populateDropdowns(data.sectors, data.themes);
      renderTable();
      if (!currentStock && filteredStocks.length > 0) {
        selectStock(filteredStocks[0].symbol);
      }
    })
    .catch(err => console.error('Failed to load stocks:', err));
}

function updateKPIs(k) {
  if (!k) return;
  document.getElementById('kpi_total').textContent = k.total.toLocaleString();
  document.getElementById('kpi_rs90').textContent = k.rs90_count.toLocaleString();
  document.getElementById('kpi_stage2').textContent = k.stage2_count.toLocaleString();
  document.getElementById('kpi_near_high').textContent = k.near_high_count.toLocaleString();
  document.getElementById('kpi_spy_bench').textContent = `1M: ${k.spy_1m > 0 ? '+' : ''}${k.spy_1m}% • 3M: ${k.spy_3m > 0 ? '+' : ''}${k.spy_3m}%`;
  document.getElementById('kpi_spy_sub').textContent = `1Y: ${k.spy_1y > 0 ? '+' : ''}${k.spy_1y}% Benchmark`;
}

function populateDropdowns(sectors, themes) {
  const secSel = document.getElementById('filter_sector');
  const thmSel = document.getElementById('filter_theme');
  if (secSel.options.length <= 1 && sectors) {
    sectors.forEach(s => {
      const opt = document.createElement('option');
      opt.value = s; opt.textContent = s;
      secSel.appendChild(opt);
    });
  }
  if (thmSel.options.length <= 1 && themes) {
    themes.forEach(t => {
      const opt = document.createElement('option');
      opt.value = t; opt.textContent = t;
      thmSel.appendChild(opt);
    });
  }
}

function renderTable() {
  const tbody = document.getElementById('stocks_table_body');
  tbody.innerHTML = '';

  filteredStocks.forEach((s, idx) => {
    const tr = document.createElement('tr');
    tr.id = `stock_row_${s.symbol}`;
    if (currentStock && currentStock.symbol === s.symbol) tr.classList.add('selected');

    let rsClass = 'pill-rs-lag';
    if (s.rs_score >= 90) rsClass = 'pill-rs-elite';
    else if (s.rs_score >= 80) rsClass = 'pill-rs-leader';
    else if (s.rs_score >= 70) rsClass = 'pill-rs-mid';

    const d1Color = (s.ret_1d != null && s.ret_1d >= 0) ? '#34d399' : '#f87171';
    const w1Color = (s.ret_1w != null && s.ret_1w >= 0) ? '#34d399' : '#f87171';
    const m1Color = (s.ret_1m != null && s.ret_1m >= 0) ? '#34d399' : '#f87171';
    const m3Color = (s.ret_3m != null && s.ret_3m >= 0) ? '#34d399' : '#f87171';
    const y1Color = (s.ret_1y != null && s.ret_1y >= 0) ? '#34d399' : '#f87171';

    const closeStr = (s.close != null) ? `$${Number(s.close).toFixed(2)}` : '-';
    const d1Str = (s.ret_1d != null) ? `${s.ret_1d > 0 ? '+' : ''}${Number(s.ret_1d).toFixed(1)}%` : '-';
    const w1Str = (s.ret_1w != null) ? `${s.ret_1w > 0 ? '+' : ''}${Number(s.ret_1w).toFixed(1)}%` : '-';
    const m1Str = (s.ret_1m != null) ? `${s.ret_1m > 0 ? '+' : ''}${Number(s.ret_1m).toFixed(1)}%` : '-';
    const m3Str = (s.ret_3m != null) ? `${s.ret_3m > 0 ? '+' : ''}${Number(s.ret_3m).toFixed(1)}%` : '-';
    const y1Str = (s.ret_1y != null) ? `${s.ret_1y > 0 ? '+' : ''}${Number(s.ret_1y).toFixed(1)}%` : '-';
    const adrStr = (s.adr_pct != null) ? `${Number(s.adr_pct).toFixed(1)}%` : '-';
    const dvolStr = (s.dvol_m != null) ? `$${Number(s.dvol_m).toFixed(1)}M` : '-';

    let coilHtml = '<span style="color:var(--muted);">—</span>';
    if (s.contraction_tier === 'Pinned') {
      coilHtml = '<span class="badge" style="color:#64748b; border-color:#334155;">Pinned</span>';
    } else if (s.contraction_score != null) {
      const sc = Math.round(Number(s.contraction_score));
      const sqz = (s.squeeze_bars && s.squeeze_bars > 0) ? `·${s.squeeze_bars}b` : '';
      const clr = sc >= 80 ? '#fbbf24' : (sc >= 65 ? '#22d3ee' : (sc >= 50 ? '#cbd5e1' : '#64748b'));
      const bdr = sc >= 80 ? '#b45309' : (sc >= 65 ? '#0891b2' : '#334155');
      coilHtml = `<span class="badge" style="color:${clr}; border-color:${bdr}; font-family:monospace;">${sc}${sqz}</span>`;
    }

    let accumHtml = '<span style="color:var(--muted);">—</span>';
    if (s.accum_score != null) {
      const acc = Math.round(Number(s.accum_score));
      const aClr = acc >= 65 ? '#34d399' : (acc < 40 ? '#f87171' : 'var(--muted)');
      accumHtml = `<span style="color:${aClr}; font-weight:${acc >= 65 ? '700' : '500'}; font-family:monospace;">${acc}</span>`;
    }

    tr.innerHTML = `
      <td style="color:var(--muted);">${s.rank || (idx + 1)}</td>
      <td class="tl"><strong style="color:#fff;">${s.symbol}</strong></td>
      <td class="tl" style="max-width:140px; overflow:hidden; text-overflow:ellipsis;" title="${s.name || s.symbol}">${s.name || s.symbol}</td>
      <td><span class="${rsClass}">${s.rs_score != null ? s.rs_score : 50}</span></td>
      <td>${coilHtml}</td>
      <td>${accumHtml}</td>
      <td>${closeStr}</td>
      <td style="color:${d1Color};">${d1Str}</td>
      <td style="color:${w1Color};">${w1Str}</td>
      <td style="color:${m1Color};">${m1Str}</td>
      <td style="color:${m3Color};">${m3Str}</td>
      <td style="color:${y1Color};">${y1Str}</td>
      <td>${adrStr}</td>
      <td>${dvolStr}</td>
      <td class="tl" style="color:var(--muted); max-width:110px; overflow:hidden; text-overflow:ellipsis;">${s.sector || 'Unknown'}</td>
      <td class="tl" style="color:var(--muted); max-width:110px; overflow:hidden; text-overflow:ellipsis;">${s.theme || 'General'}</td>
    `;

    tr.onclick = () => selectStock(s.symbol);
    tbody.appendChild(tr);
  });
}

function selectStock(sym) {
  if (!sym) return;
  document.querySelectorAll('#stocks_table_body tr').forEach(r => r.classList.remove('selected'));
  const row = document.getElementById(`stock_row_${sym}`);
  if (row) {
    row.classList.add('selected');
    row.scrollIntoView({ block: 'nearest' });
  }

  const lFastest = document.getElementById('cfg_larsson_fastest').value || 32;
  let chartUrl = `/api/chart?symbol=${encodeURIComponent(sym)}&larsson_fastest=${encodeURIComponent(lFastest)}`;
  if (currentDate) {
    chartUrl += `&date=${encodeURIComponent(currentDate)}`;
  }
  if (cutChart) {
    chartUrl += `&cut_chart=true`;
  }
  fetch(chartUrl)
    .then(r => r.json())
    .then(data => {
      if (data.error) {
        console.error(data.error);
        return;
      }
      currentStock = data.stock;
      currentChartData = data;
      renderChart(data);
      renderDossier(data);
      loadAnnotations(sym);
      updateHeaderInfo(data);
    })
    .catch(err => console.error('Failed to load chart:', err));
}

function updateHeaderInfo(d) {
  document.getElementById('chart_symbol').textContent = d.symbol;
  document.getElementById('chart_name').textContent = d.stock.name || '';
  const pill = document.getElementById('chart_rs_pill');
  pill.textContent = `RS ${d.stock.rs_score}`;
  pill.className = d.stock.rs_score >= 90 ? 'pill-rs-elite' : (d.stock.rs_score >= 80 ? 'pill-rs-leader' : 'pill-rs-mid');
  const s2Badge = document.getElementById('chart_stage2_badge');
  s2Badge.style.display = d.stock.stage2 ? 'inline-block' : 'none';
  document.getElementById('lbl_enlarged_stock_count').textContent = filteredStocks.length;
}

function initChart() {
  if (typeof LightweightCharts === 'undefined') {
    setTimeout(initChart, 100);
    return;
  }
  if (chart) return;
  const container = document.getElementById('chart_tv');
  if (!container) return;
  container.innerHTML = '';

  chart = LightweightCharts.createChart(container, {
    width: container.clientWidth,
    height: container.clientHeight,
    layout: {
      background: { color: '#0c0f16' },
      textColor: '#94a3b8',
      fontSize: 11,
      fontFamily: 'monospace',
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
      rightOffset: 14,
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
    title: 'Vol MA20',
    priceScaleId: 'volume',
    priceLineVisible: false,
    lastValueVisible: false,
  });

  chart.priceScale('volume').applyOptions({
    scaleMargins: { top: 0.82, bottom: 0.0 },
  });

  // Relative strength line vs SPY (overlaid in bottom pane)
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
    title: 'RS 21EMA',
    priceScaleId: 'rs_scale',
    priceLineVisible: false,
    lastValueVisible: false,
  });
  chart.priceScale('rs_scale').applyOptions({
    scaleMargins: { top: 0.70, bottom: 0.16 },
  });

  larssonFastSeries = chart.addLineSeries({
    lineWidth: 1, color: 'rgba(250, 204, 21, 0.001)',
    priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });
  larssonSlowSeries = chart.addLineSeries({
    lineWidth: 1, color: 'rgba(56, 189, 248, 0.001)',
    priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false
  });

  candleSeries = chart.addCandlestickSeries({
    upColor: '#10b981', downColor: '#ef4444', borderVisible: false,
    wickUpColor: '#10b981', wickDownColor: '#ef4444'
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
    if (!param.time || !param.seriesPrices || !param.seriesPrices.get(candleSeries)) {
      hud.style.display = 'none';
      return;
    }
    const ohlc = param.seriesPrices.get(candleSeries);
    const vol = param.seriesPrices.get(volumeSeries) || 0;
    const e10 = param.seriesPrices.get(ema10Series);
    const e20 = param.seriesPrices.get(ema20Series);
    const s50 = param.seriesPrices.get(sma50Series);
    const rsVal = param.seriesPrices.get(rsLineSeries);

    hud.style.display = 'flex';
    hud.innerHTML = `
      <span><strong>${param.time}</strong></span>
      <span>O: ${ohlc.open.toFixed(2)}</span>
      <span>H: ${ohlc.high.toFixed(2)}</span>
      <span>L: ${ohlc.low.toFixed(2)}</span>
      <span>C: <strong style="color:${ohlc.close >= ohlc.open ? '#34d399' : '#f87171'}">${ohlc.close.toFixed(2)}</strong></span>
      <span>Vol: ${(vol / 1000).toFixed(0)}K</span>
      ${e10 ? `<span style="color:#38bdf8;">E10: ${e10.toFixed(2)}</span>` : ''}
      ${e20 ? `<span style="color:#eab308;">E20: ${e20.toFixed(2)}</span>` : ''}
      ${s50 ? `<span style="color:#ef4444;">S50: ${s50.toFixed(2)}</span>` : ''}
      ${rsVal ? `<span style="color:#a855f7;">RS: ${rsVal.toFixed(1)}</span>` : ''}
    `;
  });

  chart.timeScale().subscribeVisibleLogicalRangeChange(() => {
    scheduleLarssonRender();
    renderAllDrawings();
  });

  const canvas = document.getElementById('draw_canvas');
  canvas.addEventListener('mousedown', onCanvasMouseDown);
  canvas.addEventListener('mousemove', onCanvasMouseMove);

  window.addEventListener('resize', () => {
    if (chart && container) {
      chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
      resizeCanvas();
      scheduleLarssonRender();
    }
  });
  resizeCanvas();
}

let _rsHasLoadedChart = false;
let _rsPrevBarCount = 0;
const RS_MIN_RIGHT_OFFSET = 14;

function renderChart(data) {
  if (!chart) initChart();

  const savedLR = _rsHasLoadedChart ? chart.timeScale().getVisibleLogicalRange() : null;
  const oldCount = _rsPrevBarCount;

  candleSeries.setData(data.bars);
  volumeSeries.setData(data.volume);
  volMa20Series.setData(data.vol_ma20);
  ema10Series.setData(data.ema10);
  ema20Series.setData(data.ema20);
  sma50Series.setData(data.sma50);
  sma200Series.setData(data.sma200);

  const ov = data.overlays || {};
  if (bbUpperSeries) bbUpperSeries.setData(ov.bb_upper || []);
  if (bbLowerSeries) bbLowerSeries.setData(ov.bb_lower || []);
  if (kcUpperSeries) kcUpperSeries.setData(ov.kc_upper || []);
  if (kcLowerSeries) kcLowerSeries.setData(ov.kc_lower || []);
  if (olsUpperSeries) olsUpperSeries.setData(ov.ols_upper || []);
  if (olsLowerSeries) olsLowerSeries.setData(ov.ols_lower || []);

  if (data.rs_line && data.rs_line.length > 0) {
    rsLineSeries.setData(data.rs_line.map(x => ({ time: x.time, value: x.value })));
    rsMaSeries.setData(data.rs_line.map(x => ({ time: x.time, value: x.ma })));
  } else {
    rsLineSeries.setData([]);
    rsMaSeries.setData([]);
  }

  larssonFastSeries.setData(data.larsson.map(x => ({ time: x.time, value: x.fast || 0 })));
  larssonSlowSeries.setData(data.larsson.map(x => ({ time: x.time, value: x.slow || 0 })));

  window._currentLarssonData = data.larsson;
  scheduleLarssonRender();

  // Markers for historical EPs and Replay Snapshot
  const markers = [];
  if (data.eps && data.eps.length > 0 && document.getElementById('cfg_ep_markers').checked) {
    data.eps.forEach(ep => {
      markers.push({
        time: ep.date,
        position: 'aboveBar',
        color: '#10b981',
        shape: 'arrowDown',
        text: `EP +${ep.gap_pct}%`,
      });
    });
  }
  if (data.target_date && !data.cut_chart) {
    markers.push({
      time: data.target_date,
      position: 'belowBar',
      color: '#fbbf24',
      shape: 'arrowUp',
      text: `RS ${data.stock.rs_score} (${data.target_date})`,
    });
  }
  candleSeries.setMarkers(markers);

  chart.priceScale('right').applyOptions({ autoScale: true, scaleMargins: { top: 0.08, bottom: 0.28 } });
  const n = (data.bars || []).length;
  _rsPrevBarCount = n;
  if (!_rsHasLoadedChart || !savedLR) {
    if (n > 0) chart.timeScale().setVisibleLogicalRange({ from: 0, to: n - 1 + RS_MIN_RIGHT_OFFSET });
    _rsHasLoadedChart = true;
  } else if (n > 0) {
    const span = Math.max(15, savedLR.to - savedLR.from);
    const refLast = oldCount > 0 ? (oldCount - 1) : (n - 1);
    let rightMargin = savedLR.to - refLast;
    if (rightMargin >= -2) rightMargin = Math.max(rightMargin, RS_MIN_RIGHT_OFFSET);
    const newTo = (n - 1) + rightMargin;
    chart.timeScale().setVisibleLogicalRange({ from: newTo - span, to: newTo });
  }
  updateVisibility();
}

function renderDossier(data) {
  if (!data || !data.stock) return;
  const s = data.stock;
  const sec = data.sector || {};
  const thm = data.theme || {};

  document.getElementById('dos_rank').textContent = `#${s.rank || '-'}`;
  document.getElementById('dos_sym').textContent = s.symbol || '-';
  document.getElementById('dos_company_name').textContent = s.name || s.symbol || '-';
  document.getElementById('dos_price').textContent = s.close != null ? `$${Number(s.close).toFixed(2)}` : '-';
  const chgEl = document.getElementById('dos_chg_1d');
  if (s.ret_1d != null) {
    chgEl.textContent = `${s.ret_1d > 0 ? '+' : ''}${Number(s.ret_1d).toFixed(2)}%`;
    chgEl.style.color = s.ret_1d >= 0 ? '#34d399' : '#f87171';
  } else {
    chgEl.textContent = '-';
    chgEl.style.color = 'var(--muted)';
  }

  document.getElementById('dos_lo52').textContent = s.lo_52w != null ? `$${Number(s.lo_52w).toFixed(2)}` : '-';
  document.getElementById('dos_hi52').textContent = s.hi_52w != null ? `$${Number(s.hi_52w).toFixed(2)}` : '-';
  document.getElementById('dos_dist_hi').textContent = s.dist_52w_high != null ? `${s.dist_52w_high > 0 ? '+' : ''}${Number(s.dist_52w_high).toFixed(1)}% off High` : '-';

  // Range bar positioning
  if (s.hi_52w != null && s.lo_52w != null && s.close != null) {
    const rangeSpan = Math.max(0.01, s.hi_52w - s.lo_52w);
    const pct = Math.min(100, Math.max(0, (s.close - s.lo_52w) / rangeSpan * 100));
    document.getElementById('dos_range_fill').style.width = `${pct}%`;
    document.getElementById('dos_range_thumb').style.left = `${pct}%`;
  }

  // Multi-Timeframe Return & Alpha Table
  const retTable = document.getElementById('dos_returns_body');
  retTable.innerHTML = '';
  const horizons = [
    { label: '1-Day', ret: s.ret_1d, spy: null, alpha: null },
    { label: '1-Week', ret: s.ret_1w, spy: null, alpha: null },
    { label: '1-Month', ret: s.ret_1m, spy: (s.ret_1m != null && s.alpha_1m != null ? (s.ret_1m - s.alpha_1m) : null), alpha: s.alpha_1m },
    { label: '3-Month', ret: s.ret_3m, spy: (s.ret_3m != null && s.alpha_3m != null ? (s.ret_3m - s.alpha_3m) : null), alpha: s.alpha_3m },
    { label: '6-Month', ret: s.ret_6m, spy: null, alpha: null },
    { label: '1-Year', ret: s.ret_1y, spy: (s.ret_1y != null && s.alpha_1y != null ? (s.ret_1y - s.alpha_1y) : null), alpha: s.alpha_1y },
  ];

  horizons.forEach(h => {
    const tr = document.createElement('tr');
    const hasRet = h.ret !== null && h.ret !== undefined && !isNaN(h.ret);
    const stCol = hasRet && h.ret >= 0 ? '#34d399' : '#f87171';
    const retText = hasRet ? `${h.ret > 0 ? '+' : ''}${Number(h.ret).toFixed(1)}%` : '-';

    const hasSpy = h.spy !== null && h.spy !== undefined && !isNaN(h.spy);
    const spyCol = hasSpy && h.spy >= 0 ? '#94a3b8' : '#64748b';
    const spyText = hasSpy ? `${h.spy > 0 ? '+' : ''}${Number(h.spy).toFixed(1)}%` : '-';

    const hasAlpha = h.alpha !== null && h.alpha !== undefined && !isNaN(h.alpha);
    const aCol = hasAlpha && h.alpha >= 0 ? '#38bdf8' : '#f87171';
    const alphaText = hasAlpha ? `${h.alpha > 0 ? '+' : ''}${Number(h.alpha).toFixed(1)}%` : '-';

    tr.innerHTML = `
      <td class="tl" style="color:var(--muted); padding:3px 6px;">${h.label}</td>
      <td style="color:${stCol}; font-weight:600; padding:3px 6px;">${retText}</td>
      <td style="color:${spyCol}; padding:3px 6px;">${spyText}</td>
      <td style="color:${aCol}; font-weight:700; padding:3px 6px;">${alphaText}</td>
    `;
    retTable.appendChild(tr);
  });

  const adrVal = s.adr_pct != null ? `${Number(s.adr_pct).toFixed(2)}%` : '-';
  const adrPrice = (s.close != null && s.adr_pct != null) ? ` ($${(s.close * s.adr_pct / 100).toFixed(2)})` : '';
  document.getElementById('dos_adr').textContent = `${adrVal}${adrPrice}`;
  document.getElementById('dos_dvol').textContent = s.dvol_m != null ? `$${Number(s.dvol_m).toFixed(1)}M / day` : '-';
  const alignEl = document.getElementById('dos_alignment');
  if (s.stage2) {
    alignEl.innerHTML = '<span style="color:#22d3ee; font-weight:700;">★ Full Stage 2 Stack</span>';
  } else if (s.above_50) {
    alignEl.innerHTML = '<span style="color:#34d399;">Above 50 SMA</span>';
  } else {
    alignEl.innerHTML = '<span style="color:#f87171;">Below 50 SMA (Consolidating)</span>';
  }

  // Sector Card
  document.getElementById('dos_sector_name').textContent = sec.name || 'Unknown';
  document.getElementById('dos_sector_diag').textContent = sec.macro_desc || sec.macro_diag || '-';
  document.getElementById('dos_sec_1w').textContent = sec.w1_ret !== undefined && sec.w1_ret !== null ? `${sec.w1_ret > 0 ? '+' : ''}${Number(sec.w1_ret).toFixed(1)}%` : '-';
  document.getElementById('dos_sec_1m').textContent = sec.m1_pctile != null ? `${Number(sec.m1_pctile).toFixed(0)}th %ile` : '-';
  document.getElementById('dos_sec_3m').textContent = sec.m3_pctile != null ? `${Number(sec.m3_pctile).toFixed(0)}th %ile` : '-';
  document.getElementById('dos_sec_ytd').textContent = sec.ytd_ret !== undefined && sec.ytd_ret !== null ? `${sec.ytd_ret > 0 ? '+' : ''}${Number(sec.ytd_ret).toFixed(1)}%` : '-';

  const secBadge = document.getElementById('dos_sec_badge');
  secBadge.textContent = sec.macro_status ? sec.macro_status.toUpperCase() : 'NEUTRAL';
  secBadge.style.color = sec.macro_status === 'tailwind' ? 'var(--green)' : (sec.macro_status === 'drag' ? 'var(--red)' : '#38bdf8');

  const secPeersContainer = document.getElementById('dos_sector_peers');
  secPeersContainer.innerHTML = '';
  if (sec.peers && sec.peers.length > 0) {
    sec.peers.forEach(p => {
      const div = document.createElement('div');
      div.className = 'peer-item';
      div.onclick = () => selectStock(p.symbol);
      const pClose = p.close != null ? `$${Number(p.close).toFixed(2)}` : '-';
      div.innerHTML = `
        <div style="display:flex; align-items:center; gap:6px;">
          <strong style="color:#fff;">${p.symbol}</strong>
          <span style="color:var(--muted); font-size:11px; max-width:120px; overflow:hidden; text-overflow:ellipsis;">${p.name || ''}</span>
        </div>
        <div style="display:flex; align-items:center; gap:6px;">
          <span class="pill-rs-elite" style="font-size:10px; padding:1px 5px;">RS ${p.rs_score != null ? p.rs_score : '-'}</span>
          <span style="font-weight:600; color:#cbd5e1;">${pClose}</span>
        </div>
      `;
      secPeersContainer.appendChild(div);
    });
  } else {
    secPeersContainer.innerHTML = '<div style="color:var(--muted); font-size:11px;">No other peers in sector.</div>';
  }

  // Theme Card
  document.getElementById('dos_theme_name').textContent = thm.name || 'General';
  document.getElementById('dos_theme_archetype').textContent = thm.primary_archetype || 'Market Baseline';
  document.getElementById('dos_thm_1w').textContent = thm.w1_ret !== undefined && thm.w1_ret !== null ? `${thm.w1_ret > 0 ? '+' : ''}${Number(thm.w1_ret).toFixed(1)}%` : '-';
  document.getElementById('dos_thm_1m').textContent = thm.m1_pctile != null ? `${Number(thm.m1_pctile).toFixed(0)}th %ile` : '-';
  document.getElementById('dos_thm_3m').textContent = thm.m3_ret !== undefined && thm.m3_ret !== null ? `${thm.m3_ret > 0 ? '+' : ''}${Number(thm.m3_ret).toFixed(1)}%` : '-';
  document.getElementById('dos_thm_score').textContent = thm.composite_score != null ? Number(thm.composite_score).toFixed(1) : '-';

  const thmBadge = document.getElementById('dos_thm_badge');
  const bType = thm.badge_type || 'neutral';
  thmBadge.textContent = bType.toUpperCase();
  thmBadge.style.color = (bType === 'surge' || bType === 'power') ? 'var(--green)' : 'var(--gold)';

  const thmPeersContainer = document.getElementById('dos_theme_peers');
  thmPeersContainer.innerHTML = '';
  if (thm.peers && thm.peers.length > 0) {
    thm.peers.forEach(p => {
      const div = document.createElement('div');
      div.className = 'peer-item';
      div.onclick = () => selectStock(p.symbol);
      div.innerHTML = `
        <div style="display:flex; align-items:center; gap:6px;">
          <strong style="color:#fff;">${p.symbol}</strong>
          <span style="color:var(--muted); font-size:11px; max-width:120px; overflow:hidden; text-overflow:ellipsis;">${p.name || ''}</span>
        </div>
        <div style="display:flex; align-items:center; gap:6px;">
          <span class="pill-rs-elite" style="font-size:10px; padding:1px 5px;">RS ${p.rs_score}</span>
          <span style="font-weight:600; color:#cbd5e1;">$${p.close.toFixed(2)}</span>
        </div>
      `;
      thmPeersContainer.appendChild(div);
    });
  } else {
    thmPeersContainer.innerHTML = '<div style="color:var(--muted); font-size:11px;">No other peers in theme.</div>';
  }

  // EP Catalyst Card
  const epCard = document.getElementById('dos_ep_card');
  const epContent = document.getElementById('dos_ep_content');
  if (data.eps && data.eps.length > 0) {
    epCard.style.display = 'flex';
    let epHtml = '';
    data.eps.slice(-3).reverse().forEach(ep => {
      epHtml += `
        <div style="background:#131a26; padding:6px; border-radius:4px; border-left:3px solid #10b981;">
          <div style="display:flex; justify-content:space-between; font-weight:700;">
            <span style="color:#34d399;">${ep.date}</span>
            <span>+${ep.gap_pct}% Gap (${ep.rvol}x Vol)</span>
          </div>
          <div style="color:var(--muted); font-size:11px; margin-top:2px;">Subtype: ${ep.subtype.toUpperCase()}</div>
        </div>
      `;
    });
    if (data.catalyst && data.catalyst.headline) {
      epHtml += `<div style="font-size:11px; color:#cbd5e1; margin-top:4px;"><strong>Catalyst:</strong> ${data.catalyst.headline}</div>`;
    }
    epContent.innerHTML = epHtml;
  } else {
    epCard.style.display = 'none';
  }

  // Volatility Contraction Dossier Card
  const co = data.contraction || {};
  const tierEl = document.getElementById('dos_coil_tier');
  const scoreEl = document.getElementById('dos_coil_score');
  if (tierEl && scoreEl) {
    const tier = co.contraction_tier || 'Loose';
    tierEl.textContent = tier;
    if (tier === 'Pinned') {
      tierEl.style.color = '#64748b';
      scoreEl.textContent = '0.0 (Pinned)';
      scoreEl.style.color = '#64748b';
    } else if (co.contraction_score != null) {
      const sc = Number(co.contraction_score);
      const clr = sc >= 80 ? '#fbbf24' : (sc >= 65 ? '#22d3ee' : (sc >= 50 ? '#cbd5e1' : '#94a3b8'));
      tierEl.style.color = clr;
      scoreEl.textContent = `${sc.toFixed(1)} / 100`;
      scoreEl.style.color = clr;
    } else {
      tierEl.style.color = '#94a3b8';
      scoreEl.textContent = '—';
      scoreEl.style.color = '#94a3b8';
    }
    document.getElementById('dos_bbw_pct').textContent = co.bbw_pct_125 != null ? `${Number(co.bbw_pct_125).toFixed(1)}%` : '—';
    document.getElementById('dos_vpr_pct').textContent = co.vpr_252 != null ? `${Number(co.vpr_252).toFixed(1)}%` : '—';
    document.getElementById('dos_sqz_bars').textContent = co.squeeze_bars != null ? (co.squeeze_bars > 0 ? `${co.squeeze_bars} bars (${co.squeeze_ratio ?? ''})` : '0 (No Squeeze)') : '—';
    document.getElementById('dos_vol_pct').textContent = co.vol_pct_60 != null ? `${Number(co.vol_pct_60).toFixed(1)}%` : '—';
    document.getElementById('dos_ols_env').textContent = co.ols_env_ratio != null ? `${Number(co.ols_env_ratio).toFixed(2)}x` : '—';
    document.getElementById('dos_accum_score').textContent = co.accum_score != null ? `${Number(co.accum_score).toFixed(1)} / 100` : '—';
  }
}

// Larsson Ribbon Render
function scheduleLarssonRender() {
  requestAnimationFrame(drawLarssonRibbon);
}

function drawLarssonRibbon() {
  const svg = document.getElementById('larsson_ribbon_svg');
  if (!svg || !chart || !window._currentLarssonData || !document.getElementById('cfg_larsson').checked) {
    if (svg) svg.innerHTML = '';
    return;
  }
  const timeScale = chart.timeScale();
  const data = window._currentLarssonData;
  if (!data || !data.length) return;

  const points = [];
  data.forEach(d => {
    const x = timeScale.timeToCoordinate(d.time);
    if (x === null) return;
    const yF = larssonFastSeries.priceToCoordinate(d.fast);
    const yS = larssonSlowSeries.priceToCoordinate(d.slow);
    if (yF === null || yS === null) return;
    points.push({ x, yF, yS, state: d.state });
  });

  if (points.length < 2) {
    svg.innerHTML = '';
    return;
  }

  let pathsHtml = '';
  for (let i = 0; i < points.length - 1; i++) {
    const p1 = points[i];
    const p2 = points[i + 1];
    let fill = 'rgba(100, 116, 139, 0.12)';
    if (p1.state === 'yellow') fill = 'rgba(234, 179, 8, 0.22)';
    else if (p1.state === 'blue') fill = 'rgba(56, 189, 248, 0.22)';

    const d = `M ${p1.x} ${p1.yF} L ${p2.x} ${p2.yF} L ${p2.x} ${p2.yS} L ${p1.x} ${p1.yS} Z`;
    pathsHtml += `<path d="${d}" fill="${fill}" />`;
  }
  svg.innerHTML = pathsHtml;
}

// Visibility toggles
function updateVisibility() {
  if (!chart) return;
  ema10Series.applyOptions({ visible: document.getElementById('cfg_ema10').checked });
  ema20Series.applyOptions({ visible: document.getElementById('cfg_ema20').checked });
  sma50Series.applyOptions({ visible: document.getElementById('cfg_sma50').checked });
  sma200Series.applyOptions({ visible: document.getElementById('cfg_sma200').checked });

  const showRS = document.getElementById('cfg_rs_line').checked;
  rsLineSeries.applyOptions({ visible: showRS });
  rsMaSeries.applyOptions({ visible: showRS });

  const showBbKc = Boolean(document.getElementById('cfg_bb_kc')?.checked);
  if (bbUpperSeries) bbUpperSeries.applyOptions({ visible: showBbKc });
  if (bbLowerSeries) bbLowerSeries.applyOptions({ visible: showBbKc });
  if (kcUpperSeries) kcUpperSeries.applyOptions({ visible: showBbKc });
  if (kcLowerSeries) kcLowerSeries.applyOptions({ visible: showBbKc });

  const showOls = Boolean(document.getElementById('cfg_ols_env')?.checked);
  if (olsUpperSeries) olsUpperSeries.applyOptions({ visible: showOls });
  if (olsLowerSeries) olsLowerSeries.applyOptions({ visible: showOls });

  volumeSeries.applyOptions({ visible: document.getElementById('cfg_volume').checked });
  volMa20Series.applyOptions({ visible: document.getElementById('cfg_volume').checked });

  scheduleLarssonRender();
}

function onLarssonSpanChange() {
  if (currentStock) selectStock(currentStock.symbol);
}

function resetChart() {
  if (chart) chart.timeScale().fitContent();
}

function toggleSettingsPanel() {
  const p = document.getElementById('chart_settings_panel');
  p.style.display = p.style.display === 'none' ? 'flex' : 'none';
}

function toggleDrawToolbar() {
  const tb = document.getElementById('chart_draw_toolbar');
  tb.style.display = tb.style.display === 'none' ? 'flex' : 'none';
}

function toggleFullscreen() {
  const ws = document.getElementById('main_workspace');
  ws.classList.toggle('fullscreen-chart-mode');
  const btn = document.getElementById('btn_chart_fullscreen');
  btn.classList.toggle('active');
  btn.textContent = ws.classList.contains('fullscreen-chart-mode') ? '🗗 Standard' : '⛶ Enlarge';

  setTimeout(() => {
    const container = document.getElementById('chart_tv');
    chart.applyOptions({ width: container.clientWidth, height: container.clientHeight });
    resizeCanvas();
    chart.timeScale().fitContent();
    scheduleLarssonRender();
  }, 50);
}

// Navigation & Filters
function onFilterChange() {
  loadStocks();
}

function setRSChip(val) {
  selectedMinRS = val;
  document.querySelectorAll('.btn-filter-chip').forEach(c => c.classList.remove('active'));
  if (val === '') document.getElementById('chip_rs_all').classList.add('active');
  else if (val === '70') document.getElementById('chip_rs_70').classList.add('active');
  else if (val === '80') document.getElementById('chip_rs_80').classList.add('active');
  else if (val === '90') document.getElementById('chip_rs_90').classList.add('active');
  else if (val === '95') document.getElementById('chip_rs_95').classList.add('active');
  loadStocks();
}

function changeSort(col) {
  if (currentSortBy === col) {
    currentSortDir = (currentSortDir === 'desc') ? 'asc' : 'desc';
  } else {
    currentSortBy = col;
    currentSortDir = (col === 'symbol' || col === 'name' || col === 'sector' || col === 'theme') ? 'asc' : 'desc';
  }
  loadStocks();
}

function stepStock(delta) {
  if (!filteredStocks.length || !currentStock) return;
  const idx = filteredStocks.findIndex(s => s.symbol === currentStock.symbol);
  if (idx === -1) return;
  let nextIdx = idx + delta;
  if (nextIdx < 0) nextIdx = filteredStocks.length - 1;
  if (nextIdx >= filteredStocks.length) nextIdx = 0;
  selectStock(filteredStocks[nextIdx].symbol);
}

// Modal Chooser
function openStockPickerModal() {
  document.getElementById('stock_picker_modal').style.display = 'flex';
  document.getElementById('modal_search').value = '';
  renderModalStocks();
  document.getElementById('modal_search').focus();
}

function closeStockPickerModal(e) {
  if (e.target.id === 'stock_picker_modal') {
    document.getElementById('stock_picker_modal').style.display = 'none';
  }
}

function renderModalStocks() {
  const container = document.getElementById('modal_stock_list');
  const term = document.getElementById('modal_search').value.trim().toUpperCase();
  const list = filteredStocks.filter(s => !term || s.symbol.includes(term) || (s.name && s.name.toUpperCase().includes(term)));
  document.getElementById('modal_stock_count').textContent = list.length;

  container.innerHTML = '';
  list.slice(0, 100).forEach(s => {
    const div = document.createElement('div');
    div.className = 'peer-item';
    div.style.marginBottom = '4px';
    div.onclick = () => {
      selectStock(s.symbol);
      document.getElementById('stock_picker_modal').style.display = 'none';
    };
    div.innerHTML = `
      <div>
        <strong style="color:#fff; font-size:13px;">${s.symbol}</strong>
        <span style="color:var(--muted); font-size:11px; margin-left:6px;">${s.name || ''}</span>
      </div>
      <div style="display:flex; align-items:center; gap:8px;">
        <span class="pill-rs-elite">RS ${s.rs_score}</span>
        <span style="color:#cbd5e1; font-weight:700;">$${s.close.toFixed(2)}</span>
      </div>
    `;
    container.appendChild(div);
  });
}

// Drawing tool canvas
function resizeCanvas() {
  const canvas = document.getElementById('draw_canvas');
  if (!canvas) return;
  canvas.width = canvas.parentElement.clientWidth;
  canvas.height = canvas.parentElement.clientHeight;
  renderAllDrawings();
}

function setDrawTool(t) {
  drawTool = t;
  document.querySelectorAll('.draw-btn').forEach(b => b.classList.remove('active'));
  const btn = document.getElementById(`btn_tool_${t}`);
  if (btn) btn.classList.add('active');
  const canvas = document.getElementById('draw_canvas');
  canvas.style.pointerEvents = (t === 'cursor') ? 'none' : 'auto';
}

function onCanvasMouseDown(e) {
  if (drawTool === 'cursor') return;
  const rect = e.target.getBoundingClientRect();
  const x = e.clientX - rect.left;
  const y = e.clientY - rect.top;

  if (drawTool === 'hline') {
    const price = candleSeries.coordinateToPrice(y);
    drawings.push({ type: 'hline', price, color: '#38bdf8' });
    saveAnnotations();
    renderAllDrawings();
    setDrawTool('cursor');
    return;
  }

  isDrawing = true;
  currentDrawing = {
    type: drawTool,
    x1: x, y1: y,
    t1: chart.timeScale().coordinateToTime(x),
    p1: candleSeries.coordinateToPrice(y),
    x2: x, y2: y,
  };
}

function onCanvasMouseMove(e) {
  if (!isDrawing || !currentDrawing) return;
  const rect = e.target.getBoundingClientRect();
  currentDrawing.x2 = e.clientX - rect.left;
  currentDrawing.y2 = e.clientY - rect.top;
  renderAllDrawings();
}

window.addEventListener('mouseup', () => {
  if (isDrawing && currentDrawing) {
    isDrawing = false;
    currentDrawing.t2 = chart.timeScale().coordinateToTime(currentDrawing.x2);
    currentDrawing.p2 = candleSeries.coordinateToPrice(currentDrawing.y2);
    drawings.push(currentDrawing);
    currentDrawing = null;
    saveAnnotations();
    renderAllDrawings();
  }
});

function renderAllDrawings() {
  const canvas = document.getElementById('draw_canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const timeScale = chart ? chart.timeScale() : null;

  drawings.forEach(d => {
    if (d.type === 'hline') {
      const y = candleSeries.priceToCoordinate(d.price);
      if (y !== null) {
        ctx.strokeStyle = d.color || '#38bdf8';
        ctx.lineWidth = 1.5;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(0, y); ctx.lineTo(canvas.width, y);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = '#38bdf8';
        ctx.font = '10px monospace';
        ctx.fillText(`$${d.price.toFixed(2)}`, canvas.width - 55, y - 4);
      }
    } else if (d.type === 'line' || d.type === 'measure') {
      let x1 = d.x1, y1 = d.y1, x2 = d.x2, y2 = d.y2;
      if (timeScale && d.t1 && d.p1) {
        const cx1 = timeScale.timeToCoordinate(d.t1);
        const cy1 = candleSeries.priceToCoordinate(d.p1);
        if (cx1 !== null && cy1 !== null) { x1 = cx1; y1 = cy1; }
      }
      if (timeScale && d.t2 && d.p2) {
        const cx2 = timeScale.timeToCoordinate(d.t2);
        const cy2 = candleSeries.priceToCoordinate(d.p2);
        if (cx2 !== null && cy2 !== null) { x2 = cx2; y2 = cy2; }
      }

      ctx.strokeStyle = d.type === 'measure' ? '#f59e0b' : '#38bdf8';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.stroke();

      if (d.type === 'measure' && d.p1 && d.p2) {
        const pct = ((d.p2 / d.p1 - 1.0) * 100);
        ctx.fillStyle = pct >= 0 ? '#34d399' : '#f87171';
        ctx.font = '11px monospace';
        ctx.fillText(`${pct > 0 ? '+' : ''}${pct.toFixed(2)}%`, x2 + 5, y2 - 5);
      }
    }
  });

  // Current drawing preview
  if (currentDrawing) {
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(currentDrawing.x1, currentDrawing.y1);
    ctx.lineTo(currentDrawing.x2, currentDrawing.y2);
    ctx.stroke();
  }
}

function clearDrawings() {
  drawings = [];
  saveAnnotations();
  renderAllDrawings();
}

function loadAnnotations(sym) {
  fetch(`/api/annotations?symbol=${encodeURIComponent(sym)}`)
    .then(r => r.json())
    .then(data => {
      drawings = data.drawings || [];
      renderAllDrawings();
    })
    .catch(() => { drawings = []; renderAllDrawings(); });
}

function saveAnnotations() {
  if (!currentStock) return;
  fetch('/api/annotations', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ symbol: currentStock.symbol, drawings: drawings })
  });
}

// TradingView Watchlist Export Functions
function openTradingViewExportModal() {
  const modal = document.getElementById('tv_export_modal');
  if (!modal) return;
  modal.style.display = 'flex';
  const allCountEl = document.getElementById('tv_export_all_count');
  if (allCountEl) allCountEl.textContent = filteredStocks.length;
  updateTVExportPreview();
}

function closeTVExportModal(e) {
  if (e.target.id === 'tv_export_modal') {
    document.getElementById('tv_export_modal').style.display = 'none';
  }
}

function setTVExportN(n) {
  const input = document.getElementById('tv_export_n');
  if (input) input.value = n;
  ['30', '50', '100', 'all'].forEach(k => {
    const chip = document.getElementById(`btn_chip_tv_${k}`);
    if (chip) chip.classList.remove('active');
  });
  if (n === 30) document.getElementById('btn_chip_tv_30')?.classList.add('active');
  else if (n === 50) document.getElementById('btn_chip_tv_50')?.classList.add('active');
  else if (n === 100) document.getElementById('btn_chip_tv_100')?.classList.add('active');
  else if (n >= filteredStocks.length) document.getElementById('btn_chip_tv_all')?.classList.add('active');
  updateTVExportPreview();
}

function updateTVExportPreview() {
  const input = document.getElementById('tv_export_n');
  let n = parseInt(input ? input.value : 30) || 30;
  n = Math.max(1, Math.min(n, filteredStocks.length || 1));

  const formatEl = document.querySelector('input[name="tv_format"]:checked');
  const isNewline = formatEl && formatEl.value === 'newline';
  const delimiter = isNewline ? String.fromCharCode(10) : ', ';

  const topNStocks = filteredStocks.slice(0, n);
  const symbols = topNStocks.map(s => s.symbol);
  const previewText = symbols.join(delimiter);

  const previewEl = document.getElementById('tv_export_preview');
  if (previewEl) previewEl.value = previewText;

  const statsEl = document.getElementById('tv_export_stats_lbl');
  if (statsEl) {
    const activeDate = currentDate || 'Latest';
    statsEl.textContent = `Selected top ${symbols.length} of ${filteredStocks.length} symbols (${activeDate})`;
  }
}

function copyTVExportToClipboard() {
  const previewEl = document.getElementById('tv_export_preview');
  if (!previewEl || !previewEl.value) return;

  navigator.clipboard.writeText(previewEl.value).then(() => {
    const lbl = document.getElementById('lbl_copy_tv');
    if (lbl) {
      const orig = lbl.textContent;
      lbl.textContent = '✅ Copied to Clipboard!';
      lbl.style.color = '#34d399';
      setTimeout(() => {
        lbl.textContent = orig;
        lbl.style.color = '';
      }, 2000);
    }
  }).catch(err => {
    console.error('Clipboard copy failed:', err);
    previewEl.select();
    document.execCommand('copy');
  });
}

function downloadTVExportFile() {
  const previewEl = document.getElementById('tv_export_preview');
  if (!previewEl || !previewEl.value) return;

  const input = document.getElementById('tv_export_n');
  const n = parseInt(input ? input.value : 30) || 30;
  const activeDate = currentDate || new Date().toISOString().slice(0, 10);
  const filename = `TradingView_Watchlist_RS_Top_${n}_${activeDate}.txt`;

  const blob = new Blob([previewEl.value], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function recomputeRS() {
  if (!confirm('Re-calculate Relative Strength scores across the universe?')) return;
  fetch('/api/recompute_rs', { method: 'POST' })
    .then(r => r.json())
    .then(() => {
      alert('Relative strength dataset recalculated successfully.');
      loadStocks();
    });
}

// Keyboard shortcuts
window.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT' || e.target.tagName === 'SELECT' || e.target.tagName === 'TEXTAREA') return;
  if (e.key === 'ArrowDown' || e.key === 'ArrowRight' || e.key === 'j' || e.key === ' ') {
    e.preventDefault();
    stepStock(1);
    const sel = document.querySelector('tbody tr.selected');
    if (sel) sel.scrollIntoView({ block: 'nearest' });
  } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft' || e.key === 'k') {
    e.preventDefault();
    stepStock(-1);
    const sel = document.querySelector('tbody tr.selected');
    if (sel) sel.scrollIntoView({ block: 'nearest' });
  } else if (e.key === 'Home' && filteredStocks && filteredStocks.length) {
    e.preventDefault();
    selectStock(filteredStocks[0].symbol);
    const sel = document.querySelector('tbody tr.selected');
    if (sel) sel.scrollIntoView({ block: 'nearest' });
  } else if (e.key === 'End' && filteredStocks && filteredStocks.length) {
    e.preventDefault();
    selectStock(filteredStocks[filteredStocks.length - 1].symbol);
    const sel = document.querySelector('tbody tr.selected');
    if (sel) sel.scrollIntoView({ block: 'nearest' });
  } else if (e.key === '/' || (e.ctrlKey && e.key === 'k') || (e.metaKey && e.key === 'k')) {
    e.preventDefault();
    openStockPickerModal();
  } else if (e.key === 'Escape') {
    document.getElementById('stock_picker_modal').style.display = 'none';
    const tvModal = document.getElementById('tv_export_modal');
    if (tvModal) tvModal.style.display = 'none';
    document.getElementById('chart_settings_panel').style.display = 'none';
    document.getElementById('chart_draw_toolbar').style.display = 'none';
  }
});

// Boot
window.addEventListener('DOMContentLoaded', () => {
  initChart();
  loadAvailableDates();
  loadStocks();
});
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


def main():
    parser = argparse.ArgumentParser(description="Relative Strength (RS) Universe Explorer")
    parser.add_argument("--port", type=int, default=8786, help="Port to serve on (default: 8786)")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host interface (default: 127.0.0.1)")
    parser.add_argument("--recompute", action="store_true", help="Force recomputation of RS universe dataset")
    args = parser.parse_args()

    if args.recompute:
        compute_universe_rs(force=True)

    print(f"Starting Relative Strength (RS) Universe Explorer on http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
