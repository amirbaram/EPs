"""Bridge to EPs datastore, watchlists & key structural strategy levels (PDH/PDL/EMA/EP D1H/D1L)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .config import DATA_DIR, DEFAULT_INSTRUMENTS


def load_eps_structural_levels(symbol: str) -> Dict[str, float]:
    """Safely fetch PDH/PDL/PDC, 10/21 EMA, 50 SMA, 52W High & recent EP D1H/D1L if available."""
    sym = str(symbol or "").strip().upper().lstrip("/")
    levels: Dict[str, float] = {}
    if not sym:
        return levels

    # 1. Daily bar structural levels from EPs datastore
    try:
        import datastore

        df = datastore.load_bars(sym)
        if df is not None and len(df) >= 2:
            df = df.sort_index()
            prev = df.iloc[-1]
            col_h = "High" if "High" in df.columns else "high"
            col_l = "Low" if "Low" in df.columns else "low"
            col_c = "Close" if "Close" in df.columns else "close"
            levels["PDH"] = round(float(prev[col_h]), 2)
            levels["PDL"] = round(float(prev[col_l]), 2)
            levels["PDC"] = round(float(prev[col_c]), 2)
            close_s = df[col_c].astype(float)
            if len(close_s) >= 10:
                levels["EMA10"] = round(float(close_s.ewm(span=10, adjust=False).mean().iloc[-1]), 2)
            if len(close_s) >= 21:
                levels["EMA21"] = round(float(close_s.ewm(span=21, adjust=False).mean().iloc[-1]), 2)
            if len(close_s) >= 50:
                levels["SMA50"] = round(float(close_s.rolling(50).mean().iloc[-1]), 2)
            if len(close_s) >= 200:
                levels["SMA200"] = round(float(close_s.rolling(200).mean().iloc[-1]), 2)
            if len(df) >= 20:
                hi_win = df[col_h].astype(float).tail(252)
                levels["52WH"] = round(float(hi_win.max()), 2)
    except Exception:
        pass

    # 2. Recent EP strategy Day-1 High / Day-1 Low levels
    ep_path = DATA_DIR / "simulations" / "optimized_ep_strategy_trades.parquet"
    if ep_path.exists():
        try:
            tdf = pd.read_parquet(ep_path)
            sym_col = "symbol" if "symbol" in tdf.columns else ("ticker" if "ticker" in tdf.columns else "")
            if sym_col:
                sub = tdf[tdf[sym_col].astype(str).str.upper() == sym]
                if not sub.empty:
                    last = sub.iloc[-1]
                    for src, dst in (("d1_high", "EP_D1H"), ("day1_high", "EP_D1H"), ("d1_low", "EP_D1L"), ("day1_low", "EP_D1L")):
                        if src in last and pd.notna(last[src]):
                            levels[dst] = round(float(last[src]), 2)
        except Exception:
            pass

    return levels


def load_watchlists() -> Dict[str, List[Dict[str, Any]]]:
    """Return Futures presets, Flagship Equities, and user EPs watchlists."""
    futures = [
        {"symbol": s, "description": spec.description, "sec_type": "FUT", "exchange": spec.exchange}
        for s, spec in DEFAULT_INSTRUMENTS.items()
        if spec.is_future
    ]
    equities = [
        {"symbol": s, "description": spec.description, "sec_type": "STK", "exchange": spec.exchange}
        for s, spec in DEFAULT_INSTRUMENTS.items()
        if not spec.is_future
    ]
    eps_list: List[Dict[str, Any]] = []
    try:
        import datastore

        for sym in sorted(datastore.user_watchlist_symbols())[:60]:
            s = str(sym).upper()
            if s and s not in DEFAULT_INSTRUMENTS:
                eps_list.append({"symbol": s, "description": "EPs Watchlist", "sec_type": "STK", "exchange": "SMART"})
    except Exception:
        pass
    return {"futures": futures, "equities": equities, "eps_watchlist": eps_list}
