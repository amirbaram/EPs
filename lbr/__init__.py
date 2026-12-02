"""LBR & Shannon Quantitative Trading Engine (v8.2 / Screener v7.2)."""

from lbr.lbr_shannon_engine import (
    PLAYBOOK_META,
    build_playbook_dashboard,
    build_shannon_mtf_guidance,
    get_universe_symbols,
    load_symbol_timeframe_bars,
    run_lbr_engine,
    scan_symbol_multitimeframe,
    scan_universe_lbr,
    tv_atr,
    tv_ema,
    tv_rma,
    tv_rsi,
    verify_invariants_and_parity,
)

__all__ = [
    "PLAYBOOK_META",
    "build_playbook_dashboard",
    "build_shannon_mtf_guidance",
    "get_universe_symbols",
    "load_symbol_timeframe_bars",
    "run_lbr_engine",
    "scan_symbol_multitimeframe",
    "scan_universe_lbr",
    "tv_atr",
    "tv_ema",
    "tv_rma",
    "tv_rsi",
    "verify_invariants_and_parity",
]
