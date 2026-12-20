#!/usr/bin/env python3
"""cot_engine.py — CFTC Commitments of Traders (COT) Data Engine & Situation Interpreter.

Fetches free, official CFTC Legacy Futures-Only (6dca-aqww) data from the CFTC
Public Reporting Environment (Socrata SODA API), caches it locally in Parquet
(`data/cot/cot_legacy_futures.parquet`), computes rolling 1Y/3Y ranges, COT
Indices, Z-scores, flow decompositions (fresh buying vs. short covering), and
generates a structured, asset-class-aware interpretation explaining what the
current positioning points towards.
"""
from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cot"
CACHE_PATH = DATA_DIR / "cot_legacy_futures.parquet"
TFF_CACHE_PATH = DATA_DIR / "cot_tff_futures.parquet"

CFTC_LEGACY_FUTURES_URL = "https://publicreporting.cftc.gov/resource/6dca-aqww.json"
CFTC_TFF_FUTURES_URL = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"
TFF_GROUPS = {"INDICES", "RATES", "CURRENCIES", "CRYPTO"}

# Curated catalog of liquid futures contracts verified against CFTC 6dca-aqww
CONTRACTS: List[Dict[str, Any]] = [
    # INDICES
    {"symbol": "ES", "name": "S&P 500 E-Mini", "code": "13874A", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "NQ", "name": "Nasdaq 100 E-Mini", "code": "209742", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "YM", "name": "Dow Futures E-Mini", "code": "124603", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "RTY", "name": "Russell 2000 E-Mini", "code": "239742", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "EMD", "name": "S&P Midcap 400 E-Mini", "code": "33874A", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "VX", "name": "S&P 500 VIX Futures", "code": "1170E1", "group": "INDICES", "is_commodity": False, "is_inverse_vol": True},
    {"symbol": "MES", "name": "S&P 500 Micro E-Mini", "code": "13874U", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "MNQ", "name": "Nasdaq 100 Micro E-Mini", "code": "209747", "group": "INDICES", "is_commodity": False, "is_inverse_vol": False},

    # METALS
    {"symbol": "GC", "name": "Gold", "code": "088691", "group": "METALS", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "SI", "name": "Silver", "code": "084691", "group": "METALS", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "HG", "name": "High Grade Copper", "code": "085692", "group": "METALS", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "PL", "name": "Platinum", "code": "076651", "group": "METALS", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "PA", "name": "Palladium", "code": "075651", "group": "METALS", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "ALI", "name": "Aluminum", "code": "191693", "group": "METALS", "is_commodity": True, "is_inverse_vol": False},

    # ENERGY
    {"symbol": "CL", "name": "WTI Crude Oil", "code": "067651", "group": "ENERGY", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "NG", "name": "Natural Gas (NYMEX)", "code": "023651", "group": "ENERGY", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "RB", "name": "RBOB Gasoline", "code": "111659", "group": "ENERGY", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "HO", "name": "NY Harbor ULSD (Heating Oil)", "code": "022651", "group": "ENERGY", "is_commodity": True, "is_inverse_vol": False},

    # RATES / BONDS
    {"symbol": "ZN", "name": "10-Year US Treasury Note", "code": "043602", "group": "RATES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "ZB", "name": "30-Year US Treasury Bond", "code": "020601", "group": "RATES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "ZF", "name": "5-Year US Treasury Note", "code": "044601", "group": "RATES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "ZT", "name": "2-Year US Treasury Note", "code": "042601", "group": "RATES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "SR3", "name": "3-Month SOFR", "code": "134741", "group": "RATES", "is_commodity": False, "is_inverse_vol": False},

    # CURRENCIES
    {"symbol": "DX", "name": "US Dollar Index", "code": "098662", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "6E", "name": "Euro FX", "code": "099741", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "6J", "name": "Japanese Yen", "code": "097741", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "6B", "name": "British Pound", "code": "096742", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "6A", "name": "Australian Dollar", "code": "232741", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "6C", "name": "Canadian Dollar", "code": "090741", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "6S", "name": "Swiss Franc", "code": "092741", "group": "CURRENCIES", "is_commodity": False, "is_inverse_vol": False},

    # CRYPTO
    {"symbol": "BTC", "name": "Bitcoin (CME)", "code": "133741", "group": "CRYPTO", "is_commodity": False, "is_inverse_vol": False},
    {"symbol": "ETH", "name": "Ether (CME)", "code": "146021", "group": "CRYPTO", "is_commodity": False, "is_inverse_vol": False},

    # AGRICULTURE
    {"symbol": "ZC", "name": "Corn", "code": "002602", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "ZS", "name": "Soybeans", "code": "005602", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "ZW", "name": "Wheat (SRW)", "code": "001602", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "SB", "name": "Sugar No. 11", "code": "080732", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "KC", "name": "Coffee C", "code": "083731", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "CC", "name": "Cocoa", "code": "073732", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
    {"symbol": "LE", "name": "Live Cattle", "code": "057642", "group": "AGRICULTURE", "is_commodity": True, "is_inverse_vol": False},
]

CONTRACTS_BY_SYMBOL: Dict[str, Dict[str, Any]] = {c["symbol"]: c for c in CONTRACTS}
CONTRACTS_BY_CODE: Dict[str, Dict[str, Any]] = {c["code"]: c for c in CONTRACTS}

_CACHE_LOCK = threading.Lock()
_DF_MEM: Optional[pd.DataFrame] = None
_TFF_MEM: Optional[pd.DataFrame] = None
_LAST_FETCH_TS: float = 0.0
_LAST_TFF_FETCH_TS: float = 0.0


def _http_get_json(url: str, params: Dict[str, Any], timeout: int = 30) -> Any:
    """GET JSON from CFTC API, bypassing stale localhost proxy env vars if present."""
    try:
        sess = requests.Session()
        sess.trust_env = False
        resp = sess.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        return resp.json()

TFF_NUMERIC_COLS = [
    "open_interest_all",
    "dealer_positions_long_all",
    "dealer_positions_short_all",
    "asset_mgr_positions_long",
    "asset_mgr_positions_short",
    "lev_money_positions_long",
    "lev_money_positions_short",
]

NUMERIC_COLS = [
    "open_interest_all",
    "noncomm_positions_long_all",
    "noncomm_positions_short_all",
    "noncomm_postions_spread_all",
    "comm_positions_long_all",
    "comm_positions_short_all",
    "nonrept_positions_long_all",
    "nonrept_positions_short_all",
    "change_in_open_interest_all",
    "change_in_noncomm_long_all",
    "change_in_noncomm_short_all",
    "change_in_comm_long_all",
    "change_in_comm_short_all",
    "change_in_nonrept_long_all",
    "change_in_nonrept_short_all",
]


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _fmt_int(n: float) -> str:
    v = int(round(n))
    return f"{v:+,d}" if v != 0 else "0"


def _fmt_abs(n: float) -> str:
    return f"{int(round(abs(n))):,d}"


def fetch_cftc_history(
    years: int = 6,
    codes: Optional[List[str]] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch Legacy Futures-Only COT data from CFTC SODA API for tracked contracts."""
    target_codes = codes or [c["code"] for c in CONTRACTS]
    cutoff = (datetime.utcnow() - timedelta(days=int(years * 366))).strftime("%Y-%m-%d")

    select_cols = ",".join([
        "cftc_contract_market_code",
        "market_and_exchange_names",
        "report_date_as_yyyy_mm_dd",
        *NUMERIC_COLS,
    ])
    code_list_sql = ",".join(f"'{c}'" for c in target_codes)
    where_clause = (
        f"cftc_contract_market_code in ({code_list_sql}) "
        f"AND report_date_as_yyyy_mm_dd >= '{cutoff}T00:00:00.000'"
    )

    all_rows: List[Dict[str, Any]] = []
    limit = 50000
    offset = 0
    while True:
        params = {
            "$select": select_cols,
            "$where": where_clause,
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$limit": limit,
            "$offset": offset,
        }
        batch = _http_get_json(CFTC_LEGACY_FUTURES_URL, params=params, timeout=timeout)
        if not batch:
            break
        all_rows.extend(batch)
        if len(batch) < limit:
            break
        offset += limit

    if not all_rows:
        return pd.DataFrame()
    df = pd.DataFrame(all_rows)
    df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.strftime("%Y-%m-%d")
    df["code"] = df["cftc_contract_market_code"].astype(str).str.strip()

    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["large_net"] = df["noncomm_positions_long_all"] - df["noncomm_positions_short_all"]
    df["comm_net"] = df["comm_positions_long_all"] - df["comm_positions_short_all"]
    df["small_net"] = df["nonrept_positions_long_all"] - df["nonrept_positions_short_all"]
    df["open_interest"] = df["open_interest_all"]

    # Map symbol & group
    df["symbol"] = df["code"].map(lambda c: CONTRACTS_BY_CODE.get(c, {}).get("symbol", c))
    df["name"] = df["code"].map(lambda c: CONTRACTS_BY_CODE.get(c, {}).get("name", c))
    df["group"] = df["code"].map(lambda c: CONTRACTS_BY_CODE.get(c, {}).get("group", "OTHER"))

    df = df.drop_duplicates(subset=["code", "report_date"], keep="last")
    df = df.sort_values(["code", "report_date"]).reset_index(drop=True)
    return df


def load_cot_data(force_refresh: bool = False, max_age_hours: float = 6.0) -> pd.DataFrame:
    """Load COT dataset from memory/Parquet cache, refreshing from CFTC if missing or stale."""
    global _DF_MEM, _LAST_FETCH_TS
    with _CACHE_LOCK:
        mem_fresh = (
            _DF_MEM is not None
            and not _DF_MEM.empty
            and _LAST_FETCH_TS > 0.0
            and ((time.time() - _LAST_FETCH_TS) / 3600.0) < max_age_hours
        )
        if not force_refresh and mem_fresh:
            return _DF_MEM

        if not force_refresh and CACHE_PATH.exists():
            age_hours = (time.time() - CACHE_PATH.stat().st_mtime) / 3600.0
            try:
                cached = pd.read_parquet(CACHE_PATH)
                if not cached.empty and age_hours < max_age_hours:
                    _DF_MEM = cached
                    _LAST_FETCH_TS = CACHE_PATH.stat().st_mtime
                    return _DF_MEM
            except Exception:
                pass

        # Fetch fresh from CFTC
        try:
            fresh = fetch_cftc_history(years=6)
            if not fresh.empty:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                fresh.to_parquet(CACHE_PATH, index=False)
                _DF_MEM = fresh
                _LAST_FETCH_TS = time.time()
                return _DF_MEM
        except Exception:
            # Fallback to existing stale cache if offline
            if CACHE_PATH.exists():
                _DF_MEM = pd.read_parquet(CACHE_PATH)
                _LAST_FETCH_TS = CACHE_PATH.stat().st_mtime
                return _DF_MEM
            raise

        return pd.DataFrame()


def fetch_cftc_tff_history(
    years: int = 6,
    codes: Optional[List[str]] = None,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch Traders in Financial Futures (TFF, gpe5-46if) data for financial contracts."""
    target_codes = codes or [c["code"] for c in CONTRACTS if c["group"] in TFF_GROUPS]
    cutoff = (datetime.utcnow() - timedelta(days=int(years * 366))).strftime("%Y-%m-%d")

    select_cols = ",".join([
        "cftc_contract_market_code",
        "market_and_exchange_names",
        "report_date_as_yyyy_mm_dd",
        *TFF_NUMERIC_COLS,
    ])
    code_list_sql = ",".join(f"'{c}'" for c in target_codes)
    where_clause = (
        f"cftc_contract_market_code in ({code_list_sql}) "
        f"AND report_date_as_yyyy_mm_dd >= '{cutoff}T00:00:00.000'"
    )

    all_rows: List[Dict[str, Any]] = []
    limit = 50000
    offset = 0
    while True:
        params = {
            "$select": select_cols,
            "$where": where_clause,
            "$order": "report_date_as_yyyy_mm_dd ASC",
            "$limit": limit,
            "$offset": offset,
        }
        batch = _http_get_json(CFTC_TFF_FUTURES_URL, params=params, timeout=timeout)
        if not batch:
            break
        all_rows.extend(batch)
        if len(batch) < limit:
            break
        offset += limit

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df["report_date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"]).dt.strftime("%Y-%m-%d")
    df["code"] = df["cftc_contract_market_code"].astype(str).str.strip()

    for col in TFF_NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    df["asset_mgr_net"] = df["asset_mgr_positions_long"] - df["asset_mgr_positions_short"]
    df["lev_money_net"] = df["lev_money_positions_long"] - df["lev_money_positions_short"]
    df["dealer_net"] = df["dealer_positions_long_all"] - df["dealer_positions_short_all"]
    df["open_interest"] = df["open_interest_all"]

    df["symbol"] = df["code"].map(lambda c: CONTRACTS_BY_CODE.get(c, {}).get("symbol", c))
    df["name"] = df["code"].map(lambda c: CONTRACTS_BY_CODE.get(c, {}).get("name", c))
    df["group"] = df["code"].map(lambda c: CONTRACTS_BY_CODE.get(c, {}).get("group", "OTHER"))

    df = df.drop_duplicates(subset=["code", "report_date"], keep="last")
    df = df.sort_values(["code", "report_date"]).reset_index(drop=True)
    return df


def load_tff_data(force_refresh: bool = False, max_age_hours: float = 6.0) -> pd.DataFrame:
    """Load TFF dataset from memory/Parquet cache, refreshing from CFTC if missing or stale."""
    global _TFF_MEM, _LAST_TFF_FETCH_TS
    with _CACHE_LOCK:
        mem_fresh = (
            _TFF_MEM is not None
            and not _TFF_MEM.empty
            and _LAST_TFF_FETCH_TS > 0.0
            and ((time.time() - _LAST_TFF_FETCH_TS) / 3600.0) < max_age_hours
        )
        if not force_refresh and mem_fresh:
            return _TFF_MEM

        if not force_refresh and TFF_CACHE_PATH.exists():
            age_hours = (time.time() - TFF_CACHE_PATH.stat().st_mtime) / 3600.0
            try:
                cached = pd.read_parquet(TFF_CACHE_PATH)
                if not cached.empty and age_hours < max_age_hours:
                    _TFF_MEM = cached
                    _LAST_TFF_FETCH_TS = TFF_CACHE_PATH.stat().st_mtime
                    return _TFF_MEM
            except Exception:
                pass

        try:
            fresh = fetch_cftc_tff_history(years=6)
            if not fresh.empty:
                DATA_DIR.mkdir(parents=True, exist_ok=True)
                fresh.to_parquet(TFF_CACHE_PATH, index=False)
                _TFF_MEM = fresh
                _LAST_TFF_FETCH_TS = time.time()
                return _TFF_MEM
        except Exception:
            if TFF_CACHE_PATH.exists():
                _TFF_MEM = pd.read_parquet(TFF_CACHE_PATH)
                _LAST_TFF_FETCH_TS = TFF_CACHE_PATH.stat().st_mtime
                return _TFF_MEM
            return pd.DataFrame()

        return pd.DataFrame()


def compute_tff_metrics(df_contract: pd.DataFrame) -> pd.DataFrame:
    """Enrich a single financial contract's weekly TFF dataframe with COT indices, ranges & flows."""
    d = df_contract.sort_values("report_date").copy().reset_index(drop=True)
    if d.empty:
        return d

    oi_safe = d["open_interest"].replace(0.0, np.nan)
    d["asset_mgr_pct_oi"] = (100.0 * d["asset_mgr_net"] / oi_safe).fillna(0.0)
    d["lev_money_pct_oi"] = (100.0 * d["lev_money_net"] / oi_safe).fillna(0.0)
    d["dealer_pct_oi"] = (100.0 * d["dealer_net"] / oi_safe).fillna(0.0)

    for prefix in ("asset_mgr", "lev_money", "dealer"):
        col = f"{prefix}_net"
        d[f"{prefix}_cot_1y"] = _rolling_cot_index(d[col], 52)
        d[f"{prefix}_cot_3y"] = _rolling_cot_index(d[col], 156)
        d[f"{prefix}_chg_1w"] = d[col].diff(1).fillna(0.0)
        d[f"{prefix}_chg_4w"] = d[col].diff(4).fillna(0.0)

    d["asset_mgr_min_1y"] = d["asset_mgr_net"].rolling(52, min_periods=8).min()
    d["asset_mgr_max_1y"] = d["asset_mgr_net"].rolling(52, min_periods=8).max()
    d["asset_mgr_min_3y"] = d["asset_mgr_net"].rolling(156, min_periods=12).min()
    d["asset_mgr_max_3y"] = d["asset_mgr_net"].rolling(156, min_periods=12).max()

    d["lev_money_min_1y"] = d["lev_money_net"].rolling(52, min_periods=8).min()
    d["lev_money_max_1y"] = d["lev_money_net"].rolling(52, min_periods=8).max()
    d["lev_money_min_3y"] = d["lev_money_net"].rolling(156, min_periods=12).min()
    d["lev_money_max_3y"] = d["lev_money_net"].rolling(156, min_periods=12).max()

    return d


def interpret_tff_alignment(df_tff: pd.DataFrame, meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Produce a plain-English Asset Managers (Real Money) vs. Leveraged Funds (Hedge Funds) read."""
    if df_tff.empty:
        return None

    last = df_tff.iloc[-1]
    name = meta.get("name", "")
    is_rates = meta.get("group") == "RATES"
    is_inverse_vol = bool(meta.get("is_inverse_vol", False))

    am_net = _safe_float(last["asset_mgr_net"])
    lm_net = _safe_float(last["lev_money_net"])
    dl_net = _safe_float(last["dealer_net"])
    oi = _safe_float(last["open_interest"])
    am_3y = _safe_float(last["asset_mgr_cot_3y"], 50.0)
    lm_3y = _safe_float(last["lev_money_cot_3y"], 50.0)
    dl_3y = _safe_float(last["dealer_cot_3y"], 50.0)
    am_1w = _safe_float(last["asset_mgr_chg_1w"])
    lm_1w = _safe_float(last["lev_money_chg_1w"])
    am_4w = _safe_float(last["asset_mgr_chg_4w"])
    lm_4w = _safe_float(last["lev_money_chg_4w"])
    am_pct = _safe_float(last["asset_mgr_pct_oi"])
    lm_pct = _safe_float(last["lev_money_pct_oi"])

    mat = max(1000.0, 0.01 * oi)

    if is_inverse_vol:
        if lm_3y <= 20.0:
            headline = "Hedge Funds Heavily Short Volatility (Complacency)"
            tone = "caution"
            plain = (
                f"Leveraged Funds (hedge funds) sit at the {lm_3y:.0f}th percentile ({_fmt_int(lm_net)} net) in VIX, "
                f"heavily short volatility — meaning fast money is complacent and exposed to a sharp vol spike."
            )
        elif lm_3y >= 80.0:
            headline = "Hedge Funds Unwound Short-Vol (Fear / Washout)"
            tone = "bullish"
            plain = (
                f"Leveraged Funds have covered short-VIX trades ({lm_3y:.0f}% 3Y COT; {_fmt_int(lm_net)}), "
                f"which typically marks late-stage equity stress and cleaner upside risk/reward."
            )
        else:
            headline = "Balanced Institutional Volatility Positioning"
            tone = "neutral"
            plain = (
                f"Asset Managers ({_fmt_int(am_net)}, {am_3y:.0f}% 3Y) and Hedge Funds ({_fmt_int(lm_net)}, {lm_3y:.0f}% 3Y) "
                f"are both mid-range in VIX — no extreme institutional vol bet."
            )
    elif is_rates and am_net > 100000 and lm_net < -100000:
        headline = "Classic Treasury Basis-Trade Split (Real Money Long vs. Hedge Funds Short)"
        tone = "neutral"
        plain = (
            f"Asset Managers are heavily long ({_fmt_int(am_net)}, {am_3y:.0f}% 3Y) while Hedge Funds are deeply short "
            f"({_fmt_int(lm_net)}, {lm_3y:.0f}% 3Y). In Treasury futures, this mirror split is largely cash-futures basis "
            f"arbitrage (hedge funds long cash bonds / short futures) rather than pure directional bearishness."
        )
    elif am_3y >= 70.0 and lm_3y <= 30.0:
        headline = "Real Money Bullish While Hedge Funds Are Short (Squeeze Fuel)"
        tone = "bullish"
        plain = (
            f"Long-only Asset Managers (pension/mutual funds — the closest free proxy to NAAIM) are strongly positioned "
            f"({_fmt_int(am_net)}, {am_3y:.0f}% 3Y), while Hedge Funds are heavily short/underweight ({_fmt_int(lm_net)}, {lm_3y:.0f}% 3Y). "
            f"This explains why Legacy COT can look muted even when real institutional money is bullish — and creates upside squeeze fuel."
        )
    elif lm_3y >= 80.0 and am_3y <= 45.0:
        headline = "Fast Money Stretched Bullish While Real Money Stays Cautious"
        tone = "caution"
        lm_phrase = (
            f"crowded long ({lm_3y:.0f}% 3Y; {_fmt_int(lm_net)})"
            if lm_net >= 0
            else f"at a 3-year bullish extreme ({lm_3y:.0f}% 3Y; {_fmt_int(lm_net)}, least short in 3 years)"
        )
        plain = (
            f"Hedge Funds are {lm_phrase}, but real-money Asset Managers are NOT "
            f"confirming ({am_3y:.0f}% 3Y; {_fmt_int(am_net)}). Moves led by leveraged fast money without "
            f"real-money sponsorship are more prone to sharp air-pocket pullbacks."
        )
    elif am_3y >= 80.0 and lm_3y >= 80.0:
        headline = "Both Real Money & Hedge Funds Crowded Long (Max Bullish / Late-Cycle)"
        tone = "bearish"
        plain = (
            f"Both Asset Managers ({am_3y:.0f}% 3Y) and Hedge Funds ({lm_3y:.0f}% 3Y) are stretched near 3-year highs in {name}. "
            f"With both real money and fast money already all-in, incremental buying power is thin."
        )
    elif am_3y <= 25.0 and lm_3y <= 25.0:
        headline = "Broad Institutional Washout (Both Real Money & Hedge Funds Light)"
        tone = "bullish"
        plain = (
            f"Both Asset Managers ({am_3y:.0f}% 3Y) and Hedge Funds ({lm_3y:.0f}% 3Y) sit near 3-year lows in {name}. "
            f"When both real money and fast money are washed out together, downside is usually exhausted."
        )
    elif am_4w >= mat and lm_4w >= mat:
        headline = "Broad Institutional Buying (Real Money + Hedge Funds Aligned)"
        tone = "bullish"
        plain = (
            f"Over the past 4 weeks, both Asset Managers ({_fmt_int(am_4w)}) and Hedge Funds ({_fmt_int(lm_4w)}) "
            f"have been adding exposure together — strong, high-quality trend confirmation."
        )
    elif am_4w <= -mat and lm_4w <= -mat:
        headline = "Broad Institutional De-Risking (Real Money + Hedge Funds Selling)"
        tone = "bearish"
        plain = (
            f"Both Asset Managers ({_fmt_int(am_4w)}) and Hedge Funds ({_fmt_int(lm_4w)}) cut exposure over the last 4 weeks, "
            f"pointing to synchronized institutional risk reduction."
        )
    else:
        am_dir = "adding" if am_4w >= mat else ("trimming" if am_4w <= -mat else "holding steady")
        lm_dir = "adding" if lm_4w >= mat else ("cutting" if lm_4w <= -mat else "flat")
        headline = f"Asset Managers {am_dir.title()} · Hedge Funds {lm_dir.title()}"
        tone = "bullish" if (am_net > 0 and am_4w >= mat) else ("bearish" if am_4w <= -mat else "neutral")
        plain = (
            f"Real-money Asset Managers are net {_fmt_int(am_net)} ({am_3y:.0f}% 3Y; 4W {_fmt_int(am_4w)}) while "
            f"Hedge Funds are net {_fmt_int(lm_net)} ({lm_3y:.0f}% 3Y; 4W {_fmt_int(lm_4w)}). "
            f"Neither institutional group is at a crowded extreme."
        )

    return {
        "headline": headline,
        "plain_english": plain,
        "tone": tone,
        "metrics": {
            "asset_mgr_net": round(am_net),
            "lev_money_net": round(lm_net),
            "dealer_net": round(dl_net),
            "asset_mgr_cot_3y": round(am_3y, 1),
            "lev_money_cot_3y": round(lm_3y, 1),
            "dealer_cot_3y": round(dl_3y, 1),
            "asset_mgr_chg_1w": round(am_1w),
            "lev_money_chg_1w": round(lm_1w),
            "asset_mgr_chg_4w": round(am_4w),
            "lev_money_chg_4w": round(lm_4w),
            "asset_mgr_pct_oi": round(am_pct, 1),
            "lev_money_pct_oi": round(lm_pct, 1),
        },
    }


def synthesize_combined_verdict(
    analysis: Dict[str, Any],
    institutional: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Reconcile Legacy COT + TFF Institutional into one unified, easy-to-read verdict."""
    if not institutional:
        return None

    leg_bias = analysis.get("bias", "neutral")
    inst_tone = institutional.get("tone", "neutral")
    inst_headline = institutional.get("headline", "")
    m = analysis.get("metrics", {})
    small_3y = _safe_float(m.get("small_cot_3y"), 50.0)
    chg_1w = _safe_float(m.get("large_chg_1w"), 0.0)

    if "Basis-Trade" in inst_headline:
        return {
            "bias": "neutral",
            "label": "BASIS-TRADE DISTORTED — TRUST PRICE ACTION",
            "summary": (
                "Legacy COT looks extreme, but TFF confirms it is largely a hedge-fund cash-futures basis "
                "trade against long Asset Managers. Treat COT as neutral here and rely on yield/price structure."
            ),
        }

    if leg_bias == "bullish" and inst_tone == "bullish":
        return {
            "bias": "bullish",
            "label": "ALIGNED BULLISH (LEGACY + REAL MONEY AGREE)",
            "summary": (
                "Both Legacy COT and TFF Institutional positioning point bullish — strong, broad sponsorship "
                "supporting the upside trend."
            ),
        }

    if leg_bias in ("bearish", "caution") and inst_tone in ("bearish", "caution"):
        return {
            "bias": "bearish" if (leg_bias == "bearish" or inst_tone == "bearish") else "caution",
            "label": "ALIGNED BEARISH / CROWDED RISK",
            "summary": (
                "Both Legacy COT and TFF Institutional positioning warn of distribution or stretched crowding. "
                "Avoid chasing highs and tighten risk management."
            ),
        }

    if leg_bias in ("bearish", "caution") and inst_tone == "bullish":
        retail_note = f" and crowded retail ({small_3y:.0f}% 3Y)" if small_3y >= 80.0 else ""
        turn_note = " Latest 1W spec flow just turned bullish (early stabilization)." if chg_1w > 0 else ""
        return {
            "bias": "caution",
            "label": "MIXED — REAL MONEY BULLISH, SHORT-TERM CHOPPY",
            "summary": (
                f"Primary trend is still supported by Real-Money Asset Managers buying, while recent 4W "
                f"fast-money selling{retail_note} creates short-term drag.{turn_note} "
                f"Don't aggressively short against Real Money; wait for price confirmation before chasing."
            ),
        }

    if leg_bias == "bullish" and inst_tone in ("bearish", "caution"):
        return {
            "bias": "caution",
            "label": "MIXED — FAST-MONEY RALLY, REAL MONEY CAUTIOUS",
            "summary": (
                "Legacy 4W flows look constructive, but TFF shows the move is led by leveraged Hedge Funds "
                "getting stretched while Real-Money Asset Managers stay cautious. Stay with the price trend, "
                "but use tighter stops against sharp pullbacks."
            ),
        }

    if leg_bias == "neutral" and inst_tone != "neutral":
        return {
            "bias": inst_tone,
            "label": f"MILD {inst_tone.upper()} (DRIVEN BY TFF REAL MONEY)",
            "summary": (
                f"Legacy COT is balanced, so TFF institutional flows are the tiebreaker: "
                f"{institutional['plain_english']}"
            ),
        }

    if inst_tone == "neutral" and leg_bias != "neutral":
        return {
            "bias": leg_bias,
            "label": f"MILD {leg_bias.upper()} (LEGACY SIGNAL, TFF BALANCED)",
            "summary": (
                "TFF institutional positioning is mid-range while Legacy COT leans directional. "
                "Treat this as a moderate tailwind/headwind and confirm with price action."
            ),
        }

    return {
        "bias": "neutral",
        "label": "NEUTRAL — PRICE ACTION IN CHARGE",
        "summary": (
            "Both Legacy COT and TFF Institutional positioning are balanced with no crowded extremes. "
            "Let technical structure and macro catalysts lead."
        ),
    }


def _rolling_cot_index(series: pd.Series, window: int) -> pd.Series:
    """Compute Larry Williams COT Index (0-100) over a rolling window of weeks."""
    min_p = max(12, window // 4)
    r_min = series.rolling(window, min_periods=min_p).min()
    r_max = series.rolling(window, min_periods=min_p).max()
    span = (r_max - r_min).replace(0.0, np.nan)
    idx = 100.0 * (series - r_min) / span
    return idx.clip(0.0, 100.0)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    min_p = max(12, window // 4)
    mean = series.rolling(window, min_periods=min_p).mean()
    std = series.rolling(window, min_periods=min_p).std().replace(0.0, np.nan)
    return (series - mean) / std


def compute_contract_metrics(df_contract: pd.DataFrame) -> pd.DataFrame:
    """Enrich a single contract's weekly dataframe with COT indices, ranges, Z-scores & changes."""
    d = df_contract.sort_values("report_date").copy().reset_index(drop=True)
    if d.empty:
        return d

    oi_safe = d["open_interest"].replace(0.0, np.nan)
    d["large_pct_oi"] = (100.0 * d["large_net"] / oi_safe).fillna(0.0)
    d["comm_pct_oi"] = (100.0 * d["comm_net"] / oi_safe).fillna(0.0)
    d["small_pct_oi"] = (100.0 * d["small_net"] / oi_safe).fillna(0.0)

    # 1Y (52w) and 3Y (156w) COT Index
    for prefix in ("large", "comm", "small"):
        col = f"{prefix}_net"
        d[f"{prefix}_cot_1y"] = _rolling_cot_index(d[col], 52)
        d[f"{prefix}_cot_3y"] = _rolling_cot_index(d[col], 156)
        d[f"{prefix}_z_3y"] = _rolling_zscore(d[col], 156)

    # Rolling 1Y & 3Y range envelopes for Large Specs & Commercials (for chart shading)
    d["large_min_1y"] = d["large_net"].rolling(52, min_periods=8).min()
    d["large_max_1y"] = d["large_net"].rolling(52, min_periods=8).max()
    d["large_min_3y"] = d["large_net"].rolling(156, min_periods=12).min()
    d["large_max_3y"] = d["large_net"].rolling(156, min_periods=12).max()

    d["comm_min_1y"] = d["comm_net"].rolling(52, min_periods=8).min()
    d["comm_max_1y"] = d["comm_net"].rolling(52, min_periods=8).max()
    d["comm_min_3y"] = d["comm_net"].rolling(156, min_periods=12).min()
    d["comm_max_3y"] = d["comm_net"].rolling(156, min_periods=12).max()

    # 1W and 4W net changes
    d["large_chg_1w"] = d["large_net"].diff(1).fillna(0.0)
    d["comm_chg_1w"] = d["comm_net"].diff(1).fillna(0.0)
    d["small_chg_1w"] = d["small_net"].diff(1).fillna(0.0)
    d["oi_chg_1w"] = d["open_interest"].diff(1).fillna(0.0)

    d["large_chg_4w"] = d["large_net"].diff(4).fillna(0.0)
    d["comm_chg_4w"] = d["comm_net"].diff(4).fillna(0.0)
    d["small_chg_4w"] = d["small_net"].diff(4).fillna(0.0)
    d["oi_chg_4w"] = d["open_interest"].diff(4).fillna(0.0)

    # Long/short 1W & 4W deltas for flow-mechanic decomposition
    d["large_long_chg_1w"] = d["noncomm_positions_long_all"].diff(1).fillna(0.0)
    d["large_short_chg_1w"] = d["noncomm_positions_short_all"].diff(1).fillna(0.0)
    d["large_long_chg_4w"] = d["noncomm_positions_long_all"].diff(4).fillna(0.0)
    d["large_short_chg_4w"] = d["noncomm_positions_short_all"].diff(4).fillna(0.0)

    return d


def _classify_flow_mechanic(long_chg: float, short_chg: float, net_chg: float) -> Tuple[str, str]:
    """Distinguish fresh buying/shorting from short covering/long liquidation."""
    if abs(net_chg) < 1e-6:
        return ("Flat / Unchanged", "Minimal net repositioning.")
    if net_chg > 0:
        if long_chg > 0 and short_chg < 0:
            return (
                "Broad Bullish Rotation (Fresh Longs + Short Covering)",
                f"Specs added {_fmt_abs(long_chg)} longs while covering {_fmt_abs(short_chg)} shorts.",
            )
        if long_chg > abs(short_chg):
            return (
                "Fresh Long Conviction",
                f"Driven primarily by new long entries ({_fmt_int(long_chg)} longs vs {_fmt_int(short_chg)} shorts).",
            )
        return (
            "Short Covering Rally",
            f"Driven mainly by shorts closing out ({_fmt_int(short_chg)} shorts vs {_fmt_int(long_chg)} longs) rather than aggressive fresh buying.",
        )
    else:
        if short_chg > 0 and long_chg < 0:
            return (
                "Broad Bearish Rotation (Long Liquidation + Fresh Shorts)",
                f"Specs cut {_fmt_abs(long_chg)} longs and added {_fmt_abs(short_chg)} fresh shorts.",
            )
        if short_chg > abs(long_chg):
            return (
                "Fresh Short Building",
                f"Driven primarily by new short entries ({_fmt_int(short_chg)} shorts vs {_fmt_int(long_chg)} longs).",
            )
        return (
            "Long Liquidation / Profit-Taking",
            f"Driven mainly by longs taking risk off ({_fmt_int(long_chg)} longs vs {_fmt_int(short_chg)} shorts) rather than aggressive new shorting.",
        )


def interpret_cot_situation(
    df_enriched: pd.DataFrame,
    meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Explain what the current COT positioning points towards for a contract."""
    if df_enriched.empty:
        return {
            "verdict": "NO DATA",
            "bias": "neutral",
            "conviction": 0,
            "summary": "Insufficient CFTC historical records to evaluate positioning.",
            "drivers": [],
            "watch_for": "",
            "metrics": {},
        }

    last = df_enriched.iloc[-1]
    name = meta.get("name", last.get("name", ""))
    symbol = meta.get("symbol", last.get("symbol", ""))
    is_commodity = bool(meta.get("is_commodity", False))
    is_inverse_vol = bool(meta.get("is_inverse_vol", False))

    large_net = _safe_float(last["large_net"])
    comm_net = _safe_float(last["comm_net"])
    small_net = _safe_float(last["small_net"])
    oi = _safe_float(last["open_interest"])

    large_cot_3y = _safe_float(last["large_cot_3y"], 50.0)
    comm_cot_3y = _safe_float(last["comm_cot_3y"], 50.0)
    small_cot_3y = _safe_float(last["small_cot_3y"], 50.0)
    large_cot_1y = _safe_float(last["large_cot_1y"], 50.0)
    comm_cot_1y = _safe_float(last["comm_cot_1y"], 50.0)
    large_z_3y = _safe_float(last["large_z_3y"], 0.0)
    comm_z_3y = _safe_float(last["comm_z_3y"], 0.0)

    large_chg_1w = _safe_float(last["large_chg_1w"])
    comm_chg_1w = _safe_float(last["comm_chg_1w"])
    large_chg_4w = _safe_float(last["large_chg_4w"])
    comm_chg_4w = _safe_float(last["comm_chg_4w"])
    oi_chg_4w = _safe_float(last["oi_chg_4w"])
    oi_chg_4w_pct = (100.0 * oi_chg_4w / (oi - oi_chg_4w)) if (oi - oi_chg_4w) > 0 else 0.0
    # Materiality floor so tiny flat-flow noise (e.g., -188 contracts) stays Neutral
    material_flow_4w = max(1000.0, 0.01 * oi)
    is_rates = meta.get("group") == "RATES"

    flow_label_4w, flow_desc_4w = _classify_flow_mechanic(
        _safe_float(last["large_long_chg_4w"]),
        _safe_float(last["large_short_chg_4w"]),
        large_chg_4w,
    )
    flow_label_1w, flow_desc_1w = _classify_flow_mechanic(
        _safe_float(last["large_long_chg_1w"]),
        _safe_float(last["large_short_chg_1w"]),
        large_chg_1w,
    )

    drivers: List[Dict[str, str]] = []
    # Determine directional bias, regime verdict, and plain-English explanation
    if is_inverse_vol:
        # VIX futures special handling (inverse to equities)
        if large_cot_3y <= 20.0 or (large_net < -50000 and large_cot_1y <= 25.0):
            verdict = "VIX COMPLACENCY EXTREME (Equity Pullback Risk)"
            bias = "caution"
            conviction = int(min(95, 65 + (25.0 - min(large_cot_3y, 25.0)) * 1.2))
            summary = (
                f"Large speculators are heavily net short VIX ({_fmt_int(large_net)} contracts; "
                f"{large_cot_3y:.0f}% 3Y COT Index), signaling elevated equity complacency. "
                f"Historically, crowded short-volatility positioning leaves equities vulnerable to sharp "
                f"mean-reverting volatility spikes if a catalyst triggers short-vol covering."
            )
            watch_for = (
                "Watch for VIX futures turning higher with Large Specs covering shorts — that confirms "
                "a volatility expansion / equity pullback is underway."
            )
        elif large_cot_3y >= 80.0 or large_net > 0:
            verdict = "VIX FEAR / HEDGING EXTREME (Contrarian Equity Bullish)"
            bias = "bullish"
            conviction = int(min(95, 65 + max(0.0, large_cot_3y - 75.0) * 1.2))
            summary = (
                f"Speculators have unwound short-VIX carry trades and sit near 3-year highs "
                f"({_fmt_int(large_net)} contracts; {large_cot_3y:.0f}% 3Y COT Index). "
                f"Elevated hedging / fear in VIX futures typically coincides with late-stage equity "
                f"washouts and favorable medium-term risk/reward for stocks."
            )
            watch_for = (
                "Watch for VIX term structure to normalize (return to contango) and specs to resume "
                "selling VIX — that confirms equity bottoming."
            )
        else:
            verdict = "BALANCED VOLATILITY REGIME"
            bias = "neutral"
            conviction = 45
            summary = (
                f"VIX positioning is mid-range (Large Specs {_fmt_int(large_net)}; {large_cot_3y:.0f}% 3Y COT Index), "
                f"showing neither extreme complacency nor panic hedging. Volatility positioning is not a "
                f"primary headwind or tailwind for equities right now."
            )
            watch_for = "Monitor for Large Spec 3Y COT Index dropping below 15% (complacency warning) or spiking above 80% (panic washout)."
    else:
        # Standard markets (Commodities & Financials)
        # 1. Contrarian Bullish Extreme: Commercials heavily buying + Specs washed out / heavily short
        if comm_cot_3y >= 80.0 and large_cot_3y <= 25.0:
            verdict = "BULLISH ACCUMULATION / SHORT-SQUEEZE SETUP"
            bias = "bullish"
            conviction = int(min(96, 70 + (comm_cot_3y - 80.0) * 0.8 + (25.0 - large_cot_3y) * 0.5))
            if is_commodity:
                summary = (
                    f"Classic smart-money bullish extreme in {name}: Commercial hedgers sit at the "
                    f"{comm_cot_3y:.0f}th percentile of their 3-year range ({_fmt_int(comm_net)}) while "
                    f"Large Specs are washed out at the {large_cot_3y:.0f}th percentile ({_fmt_int(large_net)}). "
                    f"This points towards asymmetric upside / bottoming potential and high short-squeeze fuel once price stabilizes."
                )
            else:
                summary = (
                    f"Positioning washout in {name}: Large Speculators are stretched near 3-year lows "
                    f"({large_cot_3y:.0f}% 3Y COT Index; {_fmt_int(large_net)} net) while Commercials/Dealers hold "
                    f"the opposite side ({comm_cot_3y:.0f}% 3Y COT Index). Crowded bearish positioning points towards "
                    f"a high-probability contrarian bounce or short-covering squeeze on any bullish price trigger."
                )
            watch_for = (
                "COT marks the condition, not the exact day. Wait for a weekly higher-low or breakout above "
                "recent resistance to confirm trapped shorts are being forced to cover."
            )

        # 2. Contrarian Bearish / Crowded Long Risk: Specs maxed out + Commercials heavily selling
        elif large_cot_3y >= 80.0 and comm_cot_3y <= 25.0:
            verdict = "CROWDED LONG / TOPPING & PULLBACK RISK"
            bias = "bearish"
            conviction = int(min(95, 68 + (large_cot_3y - 80.0) * 0.8 + (25.0 - comm_cot_3y) * 0.5))
            if is_commodity:
                summary = (
                    f"Crowded speculative long extreme in {name}: Large Specs are stretched at the "
                    f"{large_cot_3y:.0f}th percentile ({_fmt_int(large_net)}, Z={large_z_3y:+.1f}σ) while "
                    f"Commercial producers are aggressively hedging/selling ({comm_cot_3y:.0f}% 3Y COT Index). "
                    f"This points towards limited incremental buying power and elevated risk of a sharp long-liquidation pullback."
                )
            else:
                summary = (
                    f"Speculative crowding in {name}: Large Specs are heavily extended near 3-year highs "
                    f"({large_cot_3y:.0f}% 3Y COT Index; {_fmt_int(large_net)} net) while Commercials are heavily "
                    f"positioned on the other side ({comm_cot_3y:.0f}% 3Y COT Index). While momentum can persist briefly, "
                    f"asymmetric risk points towards mean reversion or a sharp shakeout if momentum stalls."
                )
            watch_for = (
                "Tighten stops on existing longs. Watch for a break of key moving averages or Large Specs "
                "flipping to net liquidation over consecutive weeks to confirm a trend reversal."
            )

        # 3. Early / Active Bullish Momentum (not yet crowded, requires material 4W flow)
        elif large_chg_4w >= material_flow_4w and 35.0 <= large_cot_3y < 80.0:
            verdict = "CONSTRUCTIVE BULLISH MOMENTUM (Room to Run)"
            bias = "bullish"
            conviction = int(min(82, 55 + min(20, abs(large_z_3y) * 10)))
            summary = (
                f"Large Speculators have been actively building bullish exposure in {name} over the past 4 weeks "
                f"({_fmt_int(large_chg_4w)} contracts) and sit at {large_cot_3y:.0f}% of their 3-year range — "
                f"meaning institutional sponsorship is rising without yet hitting crowded-long exhaustion. "
                f"This points towards continued trend support."
            )
            watch_for = (
                "Constructive as long as Large Specs continue adding on dips and 3Y COT Index stays below 85% "
                "(crowded zone)."
            )

        # 4. Active Bearish Distribution / De-risking (not yet washed out, requires material 4W flow)
        elif large_chg_4w <= -material_flow_4w and 20.0 < large_cot_3y <= 65.0:
            verdict = "BEARISH DISTRIBUTION / DE-RISKING"
            bias = "bearish"
            conviction = int(min(80, 55 + min(20, abs(large_z_3y) * 10)))
            summary = (
                f"Large Speculators have been reducing net exposure in {name} over the last 4 weeks "
                f"({_fmt_int(large_chg_4w)} contracts; {flow_label_4w.lower()}), sitting at {large_cot_3y:.0f}% of "
                f"their 3-year range. Because positioning is not yet washed out (<20%), this points towards "
                f"ongoing distribution or downside vulnerability before a durable contrarian floor forms."
            )
            watch_for = (
                "Watch whether selling accelerates into a true washout (Large Spec 3Y COT < 20% and Commercials > 80%) "
                "or reverses via fresh long accumulation."
            )

        # 5. Stretched Commercials alone or Specs alone (Early Warning)
        elif comm_cot_3y >= 80.0 or large_cot_3y <= 20.0:
            verdict = "EARLY BULLISH DIVERGENCE (Washed-Out Positioning)"
            bias = "bullish"
            conviction = 66
            summary = (
                f"Positioning in {name} is leaning into bullish extreme territory "
                f"(Commercials 3Y COT {comm_cot_3y:.0f}%, Large Specs {large_cot_3y:.0f}%). "
                f"This points towards diminishing downside pressure and growing asymmetry for an upside turn."
            )
            watch_for = "Look for 4-week speculator flows to turn positive alongside improving price structure."

        elif large_cot_3y >= 80.0 or comm_cot_3y <= 20.0:
            verdict = "STRETCHED POSITIONING (Caution / Late-Cycle)"
            bias = "caution"
            conviction = 64
            summary = (
                f"Positioning in {name} is getting stretched (Large Specs 3Y COT {large_cot_3y:.0f}%, "
                f"Commercials {comm_cot_3y:.0f}%). While not a standalone sell signal, late-cycle crowding "
                f"points towards choppier upside and heightened sensitivity to negative catalysts."
            )
            watch_for = "Avoid chasing breakouts; monitor for weekly speculator long liquidation."

        # 6. Neutral / Balanced
        else:
            verdict = "NEUTRAL / BALANCED POSITIONING"
            bias = "neutral"
            conviction = 40
            summary = (
                f"Positioning in {name} is well within normal historical bounds "
                f"(Large Specs {large_cot_3y:.0f}% 3Y COT; Commercials {comm_cot_3y:.0f}% 3Y COT). "
                f"Neither side is crowded or trapped, meaning COT is neutral and price action / macro "
                f"catalysts are in the driver's seat."
            )
            watch_for = "Wait for positioning to build toward extremes (>80% or <20% 3Y COT Index) or a strong 4-week directional flow shift."

    if is_rates and large_net < -100000:
        watch_for += (
            " Note: In US Treasury/SOFR futures, heavy Large Spec short positions often reflect "
            "hedge-fund cash-futures basis arbitrage rather than pure directional bearishness."
        )

    # Build structured drivers list
    drivers.append({
        "title": "Commercials (Hedgers / Institutions)",
        "tag": f"3Y COT: {comm_cot_3y:.0f}%",
        "tone": "bullish" if comm_cot_3y >= 75 else ("bearish" if comm_cot_3y <= 25 else "neutral"),
        "detail": (
            f"Net {_fmt_int(comm_net)} ({_safe_float(last['comm_pct_oi']):+.1f}% of OI, Z={comm_z_3y:+.1f}σ). "
            f"1W change: {_fmt_int(comm_chg_1w)} | 4W change: {_fmt_int(comm_chg_4w)}."
        ),
    })

    drivers.append({
        "title": "Large Speculators (Funds / CTAs)",
        "tag": f"3Y COT: {large_cot_3y:.0f}%",
        "tone": (
            ("caution" if large_cot_3y <= 20 else ("bullish" if large_cot_3y >= 80 else "neutral"))
            if is_inverse_vol
            else ("bearish" if large_cot_3y >= 80 else ("bullish" if large_cot_3y <= 20 else "neutral"))
        ),
        "detail": (
            f"Net {_fmt_int(large_net)} ({_safe_float(last['large_pct_oi']):+.1f}% of OI, Z={large_z_3y:+.1f}σ). "
            f"1W change: {_fmt_int(large_chg_1w)} | 4W change: {_fmt_int(large_chg_4w)}."
        ),
    })

    drivers.append({
        "title": f"4-Week Flow Mechanics: {flow_label_4w}",
        "tag": f"1W: {flow_label_1w.split('(')[0].strip()}",
        "tone": "bullish" if large_chg_4w > 0 else ("bearish" if large_chg_4w < 0 else "neutral"),
        "detail": f"4W: {flow_desc_4w} Latest week: {flow_desc_1w}",
    })

    oi_tone = "bullish" if oi_chg_4w_pct >= 5.0 else ("caution" if oi_chg_4w_pct <= -5.0 else "neutral")
    oi_note = (
        "Expanding open interest signals fresh capital entering and confirms active positioning."
        if oi_chg_4w_pct >= 4.0
        else (
            "Contracting open interest points to deleveraging / position unwinding rather than fresh conviction."
            if oi_chg_4w_pct <= -4.0
            else "Open interest is steady, indicating stable participation."
        )
    )
    drivers.append({
        "title": "Open Interest & Participation",
        "tag": f"4W OI: {oi_chg_4w_pct:+.1f}%",
        "tone": oi_tone,
        "detail": f"Total OI: {int(round(oi)):,d} ({_fmt_int(oi_chg_4w)} over 4W). {oi_note}",
    })

    small_tone = "bearish" if small_cot_3y >= 80 else ("bullish" if small_cot_3y <= 20 else "neutral")
    small_note = (
        "Retail / Small Specs are crowded bullish — a classic contrarian headwind."
        if small_cot_3y >= 80
        else (
            "Retail / Small Specs are washed out bearish — a classic contrarian tailwind."
            if small_cot_3y <= 20
            else "Small Specs are in a normal range (no retail extreme)."
        )
    )
    drivers.append({
        "title": "Small Speculators (Retail Contrarian Check)",
        "tag": f"3Y COT: {small_cot_3y:.0f}%",
        "tone": small_tone,
        "detail": f"Net {_fmt_int(small_net)} ({_safe_float(last['small_pct_oi']):+.1f}% of OI). {small_note}",
    })

    return {
        "symbol": symbol,
        "name": name,
        "report_date": str(last["report_date"]),
        "verdict": verdict,
        "bias": bias,
        "conviction": conviction,
        "summary": summary,
        "drivers": drivers,
        "watch_for": watch_for,
        "metrics": {
            "large_net": round(large_net),
            "comm_net": round(comm_net),
            "small_net": round(small_net),
            "open_interest": round(oi),
            "large_cot_1y": round(large_cot_1y, 1),
            "comm_cot_1y": round(comm_cot_1y, 1),
            "large_cot_3y": round(large_cot_3y, 1),
            "comm_cot_3y": round(comm_cot_3y, 1),
            "small_cot_3y": round(small_cot_3y, 1),
            "large_z_3y": round(large_z_3y, 2),
            "comm_z_3y": round(comm_z_3y, 2),
            "large_chg_1w": round(large_chg_1w),
            "comm_chg_1w": round(comm_chg_1w),
            "large_chg_4w": round(large_chg_4w),
            "comm_chg_4w": round(comm_chg_4w),
            "oi_chg_4w_pct": round(oi_chg_4w_pct, 1),
            "flow_4w": flow_label_4w,
        },
    }


def get_contract_payload(
    symbol: str,
    years: int = 1,
    df_all: Optional[pd.DataFrame] = None,
    df_tff_all: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Return chart series + full situation interpretation (Legacy + TFF Institutional) for a contract."""
    sym = symbol.upper().strip()
    meta = CONTRACTS_BY_SYMBOL.get(sym)
    if not meta:
        raise KeyError(f"Unknown COT contract symbol: {symbol}")

    df = df_all if df_all is not None else load_cot_data()
    sub = df[df["code"] == meta["code"]].copy()
    enriched = compute_contract_metrics(sub)
    analysis = interpret_cot_situation(enriched, meta)

    # Slice to requested timeframe (1Y=52w, 2Y=104w, 3Y=156w, 5Y=260w)
    weeks = max(12, int(years) * 52)
    sliced = enriched.tail(weeks).copy()

    records: List[Dict[str, Any]] = []
    for _, row in sliced.iterrows():
        records.append({
            "date": str(row["report_date"]),
            "large_net": round(_safe_float(row["large_net"])),
            "comm_net": round(_safe_float(row["comm_net"])),
            "small_net": round(_safe_float(row["small_net"])),
            "open_interest": round(_safe_float(row["open_interest"])),
            "large_long": round(_safe_float(row["noncomm_positions_long_all"])),
            "large_short": round(_safe_float(row["noncomm_positions_short_all"])),
            "comm_long": round(_safe_float(row["comm_positions_long_all"])),
            "comm_short": round(_safe_float(row["comm_positions_short_all"])),
            "large_min_1y": round(_safe_float(row["large_min_1y"])),
            "large_max_1y": round(_safe_float(row["large_max_1y"])),
            "large_min_3y": round(_safe_float(row["large_min_3y"])),
            "large_max_3y": round(_safe_float(row["large_max_3y"])),
            "comm_min_1y": round(_safe_float(row["comm_min_1y"])),
            "comm_max_1y": round(_safe_float(row["comm_max_1y"])),
            "comm_min_3y": round(_safe_float(row["comm_min_3y"])),
            "comm_max_3y": round(_safe_float(row["comm_max_3y"])),
            "large_cot_3y": round(_safe_float(row["large_cot_3y"], 50.0), 1),
            "comm_cot_3y": round(_safe_float(row["comm_cot_3y"], 50.0), 1),
            "small_cot_3y": round(_safe_float(row["small_cot_3y"], 50.0), 1),
        })

    # Optional TFF Institutional layer (Asset Managers vs. Leveraged Funds vs. Dealers)
    tff_records: List[Dict[str, Any]] = []
    institutional: Optional[Dict[str, Any]] = None
    if meta.get("group") in TFF_GROUPS:
        tff_df = df_tff_all if df_tff_all is not None else (
            pd.DataFrame() if df_all is not None else load_tff_data()
        )
        if not tff_df.empty:
            tff_sub = tff_df[tff_df["code"] == meta["code"]].copy()
            if not tff_sub.empty:
                tff_enriched = compute_tff_metrics(tff_sub)
                institutional = interpret_tff_alignment(tff_enriched, meta)
                for _, row in tff_enriched.tail(weeks).iterrows():
                    tff_records.append({
                        "date": str(row["report_date"]),
                        "asset_mgr_net": round(_safe_float(row["asset_mgr_net"])),
                        "lev_money_net": round(_safe_float(row["lev_money_net"])),
                        "dealer_net": round(_safe_float(row["dealer_net"])),
                        "open_interest": round(_safe_float(row["open_interest"])),
                        "asset_mgr_long": round(_safe_float(row["asset_mgr_positions_long"])),
                        "asset_mgr_short": round(_safe_float(row["asset_mgr_positions_short"])),
                        "lev_money_long": round(_safe_float(row["lev_money_positions_long"])),
                        "lev_money_short": round(_safe_float(row["lev_money_positions_short"])),
                        "asset_mgr_min_1y": round(_safe_float(row["asset_mgr_min_1y"])),
                        "asset_mgr_max_1y": round(_safe_float(row["asset_mgr_max_1y"])),
                        "asset_mgr_min_3y": round(_safe_float(row["asset_mgr_min_3y"])),
                        "asset_mgr_max_3y": round(_safe_float(row["asset_mgr_max_3y"])),
                        "asset_mgr_cot_3y": round(_safe_float(row["asset_mgr_cot_3y"], 50.0), 1),
                        "lev_money_cot_3y": round(_safe_float(row["lev_money_cot_3y"], 50.0), 1),
                        "dealer_cot_3y": round(_safe_float(row["dealer_cot_3y"], 50.0), 1),
                    })

    analysis["institutional"] = institutional
    analysis["combined"] = synthesize_combined_verdict(analysis, institutional)
    if institutional:
        im = institutional["metrics"]
        analysis["drivers"].insert(0, {
            "title": f"Real Money vs. Hedge Funds (TFF): {institutional['headline']}",
            "tag": f"AM {im['asset_mgr_cot_3y']:.0f}% · HF {im['lev_money_cot_3y']:.0f}%",
            "tone": institutional["tone"],
            "detail": institutional["plain_english"],
        })

    return {
        "contract": meta,
        "years": years,
        "weeks": len(records),
        "latest_date": records[-1]["date"] if records else None,
        "series": records,
        "has_tff": bool(tff_records),
        "tff_series": tff_records,
        "analysis": analysis,
    }


def get_market_radar(df_all: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
    """Compute situation summary across all tracked contracts, sorted by extremity/conviction."""
    df = df_all if df_all is not None else load_cot_data()
    out: List[Dict[str, Any]] = []
    for meta in CONTRACTS:
        sub = df[df["code"] == meta["code"]]
        if sub.empty:
            continue
        enriched = compute_contract_metrics(sub)
        analysis = interpret_cot_situation(enriched, meta)
        m = analysis["metrics"]
        extremity = max(
            abs(m.get("large_cot_3y", 50.0) - 50.0),
            abs(m.get("comm_cot_3y", 50.0) - 50.0),
        )
        out.append({
            "symbol": meta["symbol"],
            "name": meta["name"],
            "group": meta["group"],
            "report_date": analysis["report_date"],
            "verdict": analysis["verdict"],
            "bias": analysis["bias"],
            "conviction": analysis["conviction"],
            "extremity": round(extremity, 1),
            "large_net": m["large_net"],
            "comm_net": m["comm_net"],
            "small_net": m["small_net"],
            "open_interest": m["open_interest"],
            "large_cot_3y": m["large_cot_3y"],
            "comm_cot_3y": m["comm_cot_3y"],
            "small_cot_3y": m["small_cot_3y"],
            "large_chg_1w": m["large_chg_1w"],
            "large_chg_4w": m["large_chg_4w"],
            "summary": analysis["summary"],
        })
    out.sort(key=lambda r: (-r["conviction"], -r["extremity"]))
    return out
