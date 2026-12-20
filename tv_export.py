#!/usr/bin/env python3
"""tv_export.py — Shared TradingView Symbol Normalization & Watchlist Export Helpers.

Normalizes exchange prefixes and share-class tickers for clean TradingView watchlist
import (avoiding `nan:`, `NYSEARCA:`, `BATS:`, hyphenated share-class tickers, or
erroneous `NASDAQ:` fallbacks on ETFs) and provides theme-grouped `.txt` export.
"""
from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd

import labels

ROOT = Path(__file__).resolve().parent

NASDAQ_ETFS: set[str] = {
    "AIQ", "BBH", "BOTZ", "BUG", "CIBR", "CLOU", "DRIV", "DTCR", "ESPO", "IBB",
    "IGF", "PHO", "PPH", "QQQ", "QQQM", "QTUM", "SMH", "SOCL", "SOXX", "TLT",
    "WCLD", "WGMI",
}

AMEX_ETFS: set[str] = {
    "RSP", "VXX", "VXZ", "ATMP", "SPY", "IWM", "DIA", "GLD", "SLV", "XBI",
    "XLY", "XLU", "XLP", "XLV", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK",
    "XLRE", "EWZ", "IHI", "SCHH", "USO", "COPX", "GDX", "GDXJ", "URA", "KWEB",
    "FXI", "KRE", "KBE", "ARKK", "ARKG", "IGV", "ITA", "ITB", "IYT", "PAVE",
    "MDY", "HACK", "XHB", "XME", "XOP", "XRT",
}

EXPLICIT_TV_OVERRIDES: dict[str, str] = {
    "BRK-B": "NYSE:BRK.B",
    "BRK.B": "NYSE:BRK.B",
    "BRK-A": "NYSE:BRK.A",
    "BRK.A": "NYSE:BRK.A",
    "CBOE": "CBOE:CBOE",
    "BTC-USD": "COINBASE:BTCUSD",
    "ETH-USD": "COINBASE:ETHUSD",
}

TV_TO_DATASTORE_OVERRIDES: dict[str, str] = {
    "BRK.B": "BRK-B",
    "BRK.A": "BRK-A",
    "BTCUSD": "BTC-USD",
    "ETHUSD": "ETH-USD",
}

_EXCHANGE_MAP: Optional[dict[str, str]] = None


def _normalize_exchange(val: Any) -> Optional[str]:
    """Normalize raw exchange value from universe.csv; return None for missing/NaN."""
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    s = str(val).strip().upper()
    if not s or s in ("NAN", "NONE", "NULL"):
        return None
    if s in ("NYSEARCA", "ARCA", "NYSE ARCA", "BATS"):
        return "AMEX"
    return s


def get_exchange_map() -> dict[str, str]:
    """Lazy-load symbol-to-TradingView-exchange mapping from data/universe.csv."""
    global _EXCHANGE_MAP
    if _EXCHANGE_MAP is None:
        uni_path = ROOT / "data" / "universe.csv"
        out: dict[str, str] = {}
        if uni_path.exists():
            try:
                df_uni = pd.read_csv(uni_path)
                for sym_raw, exch_raw in zip(df_uni["symbol"], df_uni["exchange"]):
                    if sym_raw is None or (isinstance(sym_raw, float) and math.isnan(sym_raw)):
                        continue
                    sym_u = str(sym_raw).strip().upper()
                    if not sym_u:
                        continue
                    exch_norm = _normalize_exchange(exch_raw)
                    if exch_norm:
                        out[sym_u] = exch_norm
            except Exception:
                out = {}
        _EXCHANGE_MAP = out
    return _EXCHANGE_MAP


def format_tv_symbol(symbol: str, exchange_map: Optional[dict[str, str]] = None) -> str:
    """Format a ticker symbol into a clean TradingView string (e.g., `NYSE:BRK.B`, `AMEX:XBI`)."""
    sym = str(symbol or "").split(":")[-1].strip().upper()
    if not sym:
        return ""

    if sym in EXPLICIT_TV_OVERRIDES:
        return EXPLICIT_TV_OVERRIDES[sym]

    # Normalize share-class hyphen (e.g. BF-B -> BF.B) without breaking crypto pairs (*-USD)
    if "-" in sym and not sym.endswith("-USD") and len(sym.split("-")[-1]) == 1:
        tv_sym = sym.replace("-", ".")
    else:
        tv_sym = sym

    if tv_sym in NASDAQ_ETFS or sym in NASDAQ_ETFS:
        return f"NASDAQ:{tv_sym}"
    if tv_sym in AMEX_ETFS or sym in AMEX_ETFS:
        return f"AMEX:{tv_sym}"

    exch_lookup = exchange_map if exchange_map is not None else get_exchange_map()
    exch = _normalize_exchange(exch_lookup.get(sym) or exch_lookup.get(tv_sym))
    if exch:
        return f"{exch}:{tv_sym}"

    # Fallback to bare symbol when exchange is unknown/missing rather than emitting nan: or guessing
    return tv_sym


def to_datastore_symbol(symbol: str) -> str:
    """Convert a TradingView-formatted or prefixed symbol back to datastore ticker convention."""
    s = str(symbol or "").split(":")[-1].strip().upper()
    if not s:
        return ""
    return TV_TO_DATASTORE_OVERRIDES.get(s, s)


def build_tv_watchlist_text(
    items: list[str] | list[dict],
    header_comment: str = "",
    group_by_theme: bool = True,
) -> str:
    """Render a TradingView-importable watchlist text, optionally grouped under `### Theme` headers."""
    exch_map = get_exchange_map()
    parsed_items: list[tuple[str, str, str]] = []
    seen_syms: set[str] = set()
    skip_labels = {"", "--", "General", "General / Other", "Unassigned", "Unknown"}

    for it in items:
        if isinstance(it, dict):
            raw_sym = str(it.get("symbol", "")).strip().upper()
            ds_sym = to_datastore_symbol(raw_sym)
            th = str(it.get("theme", "") or "").strip()
            sec = str(it.get("sector", "") or "").strip()
        else:
            raw_sym = str(it).strip().upper()
            ds_sym = to_datastore_symbol(raw_sym)
            th_list = labels.themes(ds_sym) or []
            th = th_list[0] if th_list else ""
            sec = labels.sector(ds_sym) or ""

        if not ds_sym or ds_sym in seen_syms:
            continue
        seen_syms.add(ds_sym)

        tv_sym = format_tv_symbol(ds_sym, exchange_map=exch_map)
        if not tv_sym:
            continue

        th_first = th.split(",")[0].strip() if th else ""
        if th_first and th_first not in skip_labels:
            primary_theme = th_first
        elif sec and sec not in skip_labels:
            primary_theme = sec
        else:
            primary_theme = "General / Other"

        parsed_items.append((ds_sym, tv_sym, primary_theme))

    lines: list[str] = []
    if header_comment:
        lines.append(f"### {header_comment}")

    if group_by_theme and parsed_items:
        groups: dict[str, list[str]] = defaultdict(list)
        for _, tv_sym, p_theme in parsed_items:
            groups[p_theme].append(tv_sym)

        sorted_themes = sorted(
            groups.keys(),
            key=lambda t: (1 if t.startswith("General") or t.startswith("Unassigned") else 0, -len(groups[t]), t),
        )
        for t_name in sorted_themes:
            lines.append(f"### {t_name}")
            lines.extend(groups[t_name])
    else:
        for _, tv_sym, _ in parsed_items:
            lines.append(tv_sym)

    return "\n".join(lines) + ("\n" if lines else "")
