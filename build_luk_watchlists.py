#!/usr/bin/env python3
"""build_luk_watchlists.py — Martin Luk Watchlist Generator & Exporter.

Scans the liquid universe and generates Martin Luk's 5 core watchlists:
  1. `data/watchlists/luk_potent.txt` (Daily EOD explosive movers)
  2. `data/watchlists/luk_weekly_leaders.txt` (Weekly 30D/90D relative strength leaders)
  3. `data/watchlists/luk_leading.txt` (9 > 21 > 50 EMA Stack)
  4. `data/watchlists/luk_mediocre.txt` (Tangled / Base-building)
  5. `data/watchlists/luk_lagging.txt` (9 < 21 < 50 EMA Stack)
  6. `data/watchlists/luk_consider_long.txt` (AVWAP Handshake / Pullback Setups)
  7. `data/watchlists/luk_consider_short.txt` (Weak Bounce into Declining Resistance & Climaxes)
  8. `data/watchlists/luk_summary.json` (Market Regime Breadth Meter & summary metrics)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import datastore
import labels
from luk import martin_luk_engine as luk_eng

WATCHLIST_DIR = ROOT / "data" / "watchlists"
WATCHLIST_DIR.mkdir(parents=True, exist_ok=True)

_EXCHANGE_MAP = None


def get_exchange_map() -> dict[str, str]:
    """Load symbol-to-exchange mapping from universe.csv."""
    global _EXCHANGE_MAP
    if _EXCHANGE_MAP is None:
        uni_path = ROOT / "data" / "universe.csv"
        if uni_path.exists():
            try:
                df_uni = pd.read_csv(uni_path)
                _EXCHANGE_MAP = dict(zip(df_uni["symbol"].str.upper(), df_uni["exchange"]))
            except Exception:
                _EXCHANGE_MAP = {}
        else:
            _EXCHANGE_MAP = {}
    return _EXCHANGE_MAP


_LATEST_MARKET_DATE: str | None = None


def get_latest_market_date() -> str:
    """Retrieve the latest active market trading date from SPY benchmark bars."""
    global _LATEST_MARKET_DATE
    if _LATEST_MARKET_DATE is None:
        try:
            spy_df = datastore.load_bars("SPY")
            if spy_df is not None and len(spy_df) > 0:
                _LATEST_MARKET_DATE = str(spy_df.index[-1])[:10]
        except Exception:
            pass
        if not _LATEST_MARKET_DATE:
            _LATEST_MARKET_DATE = ""
    return _LATEST_MARKET_DATE


def load_and_evaluate_symbol(symbol: str) -> dict | None:
    """Load symbol daily bars, calculate indicators, and evaluate setups."""
    clean_sym = symbol.split(":")[-1].strip().upper()
    df = datastore.load_bars(clean_sym)
    if df is None or len(df) < 50:
        return None

    # Verify stock is actively trading on the latest market date (filters out delisted/acquired tickers like QRVO)
    latest_mkt_date = get_latest_market_date()
    if latest_mkt_date:
        last_bar_date = str(df.index[-1])[:10]
        if last_bar_date < latest_mkt_date:
            return None

    ind_df = luk_eng.compute_indicators(df)
    if ind_df.empty:
        return None

    last = ind_df.iloc[-1]
    c = float(last["close"])
    if c < 5.0:
        return None

    day_dv = float(last.get("dollar_volume", 0.0) or 0.0)
    med_dv = float(last.get("med_dollar_vol20", 0.0) or 0.0)
    # Strict institutional liquidity: either today's turnover >= $100M OR 20D median >= $100M
    if day_dv < 100_000_000.0 and med_dv < 100_000_000.0:
        return None

    bucket = luk_eng.classify_bucket(last)
    is_potent = luk_eng.check_potent_scan(last, min_dollar_vol=100_000_000.0)
    is_weekly_leader = luk_eng.check_weekly_leader_scan(last, min_dollar_vol=100_000_000.0)

    long_setup = luk_eng.evaluate_consider_long(ind_df)
    short_setup = luk_eng.evaluate_consider_short(ind_df)

    sector = labels.sector(clean_sym) or "Unassigned"
    themes_list = labels.themes(clean_sym) or []
    theme = ", ".join(themes_list[:2]) if themes_list else ""

    exch_map = get_exchange_map()
    exch = exch_map.get(clean_sym, "NASDAQ")
    full_symbol = f"{exch}:{clean_sym}"

    return {
        "symbol": clean_sym,
        "full_symbol": full_symbol,
        "exchange": exch,
        "close": c,
        "pct_change": round(float(last.get("pct_change", 0.0)), 2),
        "atr_pct": round(float(last.get("atr_pct", 0.0)), 2),
        "dollar_vol_m": round(max(day_dv, med_dv) / 1_000_000.0, 1),
        "roc30": round(float(last.get("roc30", 0.0)), 1),
        "roc90": round(float(last.get("roc90", 0.0)), 1),
        "bucket": bucket,
        "sector": sector,
        "theme": theme,
        "is_potent": is_potent,
        "is_weekly_leader": is_weekly_leader,
        "long_setup": long_setup,
        "short_setup": short_setup,
    }


def _to_json_serializable(val: Any) -> Any:
    """Recursively convert numpy types to native Python types for clean json.dump."""
    if isinstance(val, (np.integer, np.int64, np.int32)):
        return int(val)
    if isinstance(val, (np.floating, np.float64, np.float32)):
        return float(val)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, dict):
        return {k: _to_json_serializable(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_to_json_serializable(v) for v in val]
    return val


def write_watchlist_file(
    filename: str,
    items: list[str] | list[dict],
    header_comment: str = "",
    group_by_theme: bool = True,
    target_dir: Path | None = None,
):
    """Write list of symbols to a plain-text file suitable for TradingView import with exchange prefix and theme sections."""
    exch_map = get_exchange_map()
    path = (target_dir or WATCHLIST_DIR) / filename

    parsed_items = []
    for it in items:
        if isinstance(it, dict):
            sym = str(it.get("symbol", "")).strip().upper()
            th = str(it.get("theme", "")).strip()
            sec = str(it.get("sector", "")).strip()
        else:
            sym = str(it).strip().upper()
            if ":" in sym:
                sym = sym.split(":")[-1].strip()
            th_list = labels.themes(sym) or []
            th = th_list[0] if th_list else ""
            sec = labels.sector(sym) or "General"

        if not sym:
            continue

        # Extract clean primary theme or sector fallback
        primary_theme = th.split(",")[0].strip() if (th and th != "--") else (sec if (sec and sec != "Unassigned") else "General / Other")
        exch = exch_map.get(sym, "NASDAQ")
        full_sym = f"{exch}:{sym}"
        parsed_items.append((sym, full_sym, primary_theme))

    with open(path, "w") as f:
        if header_comment:
            f.write(f"### {header_comment}\n")

        if group_by_theme and parsed_items:
            from collections import defaultdict
            groups = defaultdict(list)
            for sym, full_sym, p_theme in parsed_items:
                groups[p_theme].append(full_sym)

            # Sort themes: substantive themes first by size, General/Other last
            sorted_themes = sorted(
                groups.keys(),
                key=lambda t: (1 if t.startswith("General") or t.startswith("Unassigned") else 0, -len(groups[t]), t)
            )
            for t_name in sorted_themes:
                f.write(f"### {t_name}\n")
                for fs in groups[t_name]:
                    f.write(f"{fs}\n")
        else:
            for _, full_sym, _ in parsed_items:
                f.write(f"{full_sym}\n")


def run_luk_pipeline(max_symbols: int | None = None, target_dir: Path | None = None) -> dict:
    """Run full universe scan and export all Martin Luk watchlists."""
    t0 = time.time()
    labels.load()
    out_dir = target_dir or WATCHLIST_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    all_syms = datastore.list_symbols()
    # Filter out futures or invalid ticker symbols
    clean_syms = [s for s in all_syms if not s.endswith("=F") and not s.startswith("^") and "." not in s]
    if max_symbols:
        clean_syms = clean_syms[:max_symbols]

    print(f"[*] Running Martin Luk Watchlist Scanner across {len(clean_syms)} symbols...")

    results = []
    for s in clean_syms:
        ev = load_and_evaluate_symbol(s)
        if ev:
            results.append(ev)

    print(f"[*] Evaluated {len(results)} liquid symbols in {time.time() - t0:.2f}s")

    # Scanners (Institutional Ingestion Radar)
    potent = [r for r in results if r["is_potent"]]
    weekly_leaders = [r for r in results if r["is_weekly_leader"]]

    # Sort discovery scans
    potent.sort(key=lambda r: (r.get("pct_change", 0.0), r["dollar_vol_m"]), reverse=True)
    weekly_leaders.sort(key=lambda r: (r["roc30"], r["dollar_vol_m"]), reverse=True)

    # ==========================================================================
    # MARTIN LUK POOL MANAGEMENT & PRUNING LIFECYCLE
    # ==========================================================================
    pool_file = out_dir / "luk_momentum_pool.json"
    user_pruned_file = out_dir / "luk_user_pruned.json"
    user_pruned = set()
    if user_pruned_file.exists():
        try:
            with open(user_pruned_file, "r") as f:
                user_pruned = set(json.load(f))
        except Exception:
            user_pruned = set()

    pool = luk_eng.load_momentum_pool(pool_file)
    if not pool:
        print("[*] Seeding Martin Luk momentum pool from recent 20-session history...")
        pool = luk_eng.seed_momentum_pool_from_history(clean_syms, datastore.load_bars, lookback_sessions=20)

    # 1. Strip any symbols user previously explicitly pruned
    pool = {k: v for k, v in pool.items() if k not in user_pruned}

    # 2. Automated Baseline Pruning: Loss of Liquidity (< $30M), Loss of Volatility (< 1.8% ATR), or Buyout Pins
    results_by_sym = {r["symbol"]: r for r in results}
    auto_pruned = []
    clean_pool = {}
    for sym, meta in pool.items():
        r = results_by_sym.get(sym)
        if not r:
            auto_pruned.append((sym, "DELISTED_OR_ILLIQUID"))
            continue
        prune_why = luk_eng.check_automated_prune_reason(r)
        if prune_why:
            auto_pruned.append((sym, prune_why))
            continue
        clean_pool[sym] = meta

    if auto_pruned:
        print(f"[*] Automated Pruning: removed {len(auto_pruned)} tickers ({', '.join([f'{s}:{w}' for s, w in auto_pruned[:5]])}...)")
    pool = clean_pool

    # 3. Detect newly added scan discoveries for user review & staging
    staging_new = []
    for r in potent + weekly_leaders:
        sym = r["symbol"]
        if sym not in pool and sym not in user_pruned and not any(s["symbol"] == sym for s in staging_new):
            staging_new.append({
                "symbol": sym,
                "close": r["close"],
                "scan_type": "POTENT" if r["is_potent"] else "WEEKLY_LEADER",
                "pct_change": r.get("pct_change", 0.0),
                "roc30": r.get("roc30", 0.0),
                "roc90": r.get("roc90", 0.0),
                "atr_pct": r.get("atr_pct", 0.0),
                "dollar_vol_m": r.get("dollar_vol_m", 0.0),
                "bucket": r.get("bucket", "MEDIOCRE"),
                "sector": r.get("sector", "Unassigned"),
                "theme": r.get("theme", "--"),
            })

    staging_file = out_dir / "luk_staging_new.json"
    with open(staging_file, "w") as f:
        json.dump(_to_json_serializable(staging_new), f, indent=2)

    luk_eng.save_momentum_pool(pool, pool_file)
    pool_symbols = set(pool.keys())
    print(f"[✓] Active Martin Luk Curated Universe: {len(pool_symbols)} tickers | Staging New: {len(staging_new)} tickers")

    # 1. Curated Pool Classification (Martin Luk's Focused Universe)
    curated_results = [r for r in results if r["symbol"] in pool_symbols]
    curated_leading = [r for r in curated_results if r["bucket"] == "LEAD"]
    curated_mediocre = [r for r in curated_results if r["bucket"] == "MEDIOCRE"]
    curated_lagging = [r for r in curated_results if r["bucket"] == "LAG"]
    curated_consider_long = [r for r in curated_results if r["long_setup"] is not None]
    curated_consider_short = [r for r in curated_results if r["short_setup"] is not None]

    curated_consider_long.sort(key=lambda r: r["long_setup"]["quality_score"], reverse=True)
    curated_consider_short.sort(key=lambda r: r["short_setup"]["quality_score"], reverse=True)
    curated_leading.sort(key=lambda r: (r["roc30"], r["dollar_vol_m"]), reverse=True)
    curated_mediocre.sort(key=lambda r: r["dollar_vol_m"], reverse=True)
    curated_lagging.sort(key=lambda r: r["dollar_vol_m"], reverse=True)

    # 2. All-Liquid Market Classification (Full Census for Macro Breadth)
    all_leading = [r for r in results if r["bucket"] == "LEAD"]
    all_mediocre = [r for r in results if r["bucket"] == "MEDIOCRE"]
    all_lagging = [r for r in results if r["bucket"] == "LAG"]
    all_consider_long = [r for r in results if r["long_setup"] is not None]
    all_consider_short = [r for r in results if r["short_setup"] is not None]

    all_consider_long.sort(key=lambda r: r["long_setup"]["quality_score"], reverse=True)
    all_consider_short.sort(key=lambda r: r["short_setup"]["quality_score"], reverse=True)
    all_leading.sort(key=lambda r: (r["roc30"], r["dollar_vol_m"]), reverse=True)
    all_mediocre.sort(key=lambda r: r["dollar_vol_m"], reverse=True)
    all_lagging.sort(key=lambda r: r["dollar_vol_m"], reverse=True)

    # Market Regime Breadth (gated on SPY & QQQ index trend and broad market breadth)
    spy_df = datastore.load_bars("SPY")
    if spy_df is not None and not spy_df.empty:
        spy_df = luk_eng.compute_indicators(spy_df)
    qqq_df = datastore.load_bars("QQQ")
    if qqq_df is not None and not qqq_df.empty:
        qqq_df = luk_eng.compute_indicators(qqq_df)

    regime_all = luk_eng.calculate_market_regime(len(all_leading), len(all_lagging), spy_df=spy_df, qqq_df=qqq_df)
    regime_pool = luk_eng.calculate_market_regime(len(curated_leading), len(curated_lagging), spy_df=spy_df, qqq_df=qqq_df)

    # Export Primary Curated Watchlists (Default for TradingView & Studio, Grouped by Theme)
    write_watchlist_file("luk_consider_long.txt", curated_consider_long, "Martin Luk: Stocks to Consider Long (Curated Leaders)", target_dir=out_dir)
    write_watchlist_file("luk_consider_short.txt", curated_consider_short, "Martin Luk: Stocks to Consider Short (Curated)", target_dir=out_dir)
    write_watchlist_file("luk_potent.txt", potent, "Martin Luk: Potent Watchlist (Daily Prior-Session Explosive Movers)", target_dir=out_dir)
    write_watchlist_file("luk_weekly_leaders.txt", weekly_leaders, "Martin Luk: Weekly Performance Leaders (30D/90D RS Leaders)", target_dir=out_dir)
    write_watchlist_file("luk_leading.txt", curated_leading, "Martin Luk: Leading Bucket (Curated Momentum Pool)", target_dir=out_dir)
    write_watchlist_file("luk_mediocre.txt", curated_mediocre, "Martin Luk: Mediocre Bucket (Curated Basing/Consolidating)", target_dir=out_dir)
    write_watchlist_file("luk_lagging.txt", curated_lagging, "Martin Luk: Lagging Bucket (Curated Breakdown)", target_dir=out_dir)

    # Export Secondary All-Market Watchlists (For Macro Exploration, Grouped by Theme)
    write_watchlist_file("luk_all_consider_long.txt", all_consider_long, "Martin Luk: All Market Stocks to Consider Long", target_dir=out_dir)
    write_watchlist_file("luk_all_consider_short.txt", all_consider_short, "Martin Luk: All Market Stocks to Consider Short", target_dir=out_dir)
    write_watchlist_file("luk_all_leading.txt", all_leading, "Martin Luk: All Market Leading Bucket", target_dir=out_dir)
    write_watchlist_file("luk_all_mediocre.txt", all_mediocre, "Martin Luk: All Market Mediocre Bucket", target_dir=out_dir)
    write_watchlist_file("luk_all_lagging.txt", all_lagging, "Martin Luk: All Market Lagging Bucket", target_dir=out_dir)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "symbols_scanned": len(clean_syms),
        "liquid_universe": len(results),
        "curated_pool_size": len(pool_symbols),
        "staging_count": len(staging_new),
        "user_pruned_count": len(user_pruned),
        "market_regime": regime_all,
        "market_regime_pool": regime_pool,
        "counts": {
            "consider_long": len(curated_consider_long),
            "consider_short": len(curated_consider_short),
            "potent": len(potent),
            "weekly_leaders": len(weekly_leaders),
            "leading": len(curated_leading),
            "mediocre": len(curated_mediocre),
            "lagging": len(curated_lagging),
        },
        "all_counts": {
            "consider_long": len(all_consider_long),
            "consider_short": len(all_consider_short),
            "leading": len(all_leading),
            "mediocre": len(all_mediocre),
            "lagging": len(all_lagging),
        },
        "top_consider_long": [
            {
                "symbol": r["symbol"],
                "close": r["close"],
                "dollar_vol_m": r["dollar_vol_m"],
                "setup": r["long_setup"],
            }
            for r in curated_consider_long[:15]
        ],
        "top_consider_short": [
            {
                "symbol": r["symbol"],
                "close": r["close"],
                "dollar_vol_m": r["dollar_vol_m"],
                "setup": r["short_setup"],
            }
            for r in curated_consider_short[:15]
        ],
    }

    summary_path = out_dir / "luk_summary.json"
    with open(summary_path, "w") as f:
        json.dump(_to_json_serializable(summary), f, indent=2)

    print(f"[✓] Watchlists successfully generated in {WATCHLIST_DIR}:")
    print(f"    • [Curated Pool] Leading: {len(curated_leading)} | Mediocre: {len(curated_mediocre)} | Lagging: {len(curated_lagging)}")
    print(f"    • [Curated Pool] Consider Long: {len(curated_consider_long)} setups | Consider Short: {len(curated_consider_short)} setups")
    print(f"    • [All Liquid]   Leading: {len(all_leading)} | Mediocre: {len(all_mediocre)} | Lagging: {len(all_lagging)}")
    print(f"    • [Discovery]    Potent: {len(potent)} | Weekly Leaders: {len(weekly_leaders)}")
    print(f"    • Market Regime: {regime_all['regime']} ({regime_all['breadth_ratio']}% Lead Ratio) -> {regime_all['action']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Martin Luk Watchlist Generator")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of symbols to scan for testing")
    args = parser.parse_args()
    run_luk_pipeline(max_symbols=args.limit)
