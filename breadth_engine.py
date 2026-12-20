#!/usr/bin/env python3
"""breadth_engine.py — Stockbee Market Monitor Breadth Engine & Evolving-State Interpreter.

Computes daily US market breadth (Stockbee Market Monitor methodology) from local
`data/bars/*.parquet` files, caches a lightweight ~20 KB JSON snapshot to
`data/cot/market_breadth.json` (portable to Render.com with zero bar-file overhead),
and generates a concise, plain-English interpretation of the current evolving state
(comparing today vs. 5D ago and 10D ago).
"""
from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cot"
BREADTH_CACHE_PATH = DATA_DIR / "market_breadth.json"

_BREADTH_LOCK = threading.Lock()
_BREADTH_MEM: Optional[Dict[str, Any]] = None


def _clean_company_name(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if not s or s.lower() == "nan":
        return ""
    # Strip standard exchange listing suffixes while preserving concise entity names
    s = re.sub(
        r"\s*(?:-|–)?\s*(?:Class [A-Z]\s+)?(?:Common|Capital|Ordinary)\s+(?:Stock|Shares).*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(
        r"\s*(?:-|–)?\s*(?:American Depositary Shares?|Depositary Shares?|ADS|ADR)\b.*$",
        "",
        s,
        flags=re.IGNORECASE,
    )
    return s.strip(" ,-")


def _load_company_names() -> Dict[str, str]:
    """Load symbol -> cleaned company name map from universe.csv safely."""
    names: Dict[str, str] = {}
    try:
        import universe as uni
        df = uni.load_universe()
        if df is not None and not df.empty and "symbol" in df.columns and "name" in df.columns:
            for sym, nm in zip(df["symbol"], df["name"]):
                s = str(sym).strip().upper()
                if s:
                    cleaned = _clean_company_name(nm)
                    if cleaned:
                        names[s] = cleaned
    except Exception:
        pass
    return names


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def interpret_breadth_state(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a concise interpretation of the current evolving breadth state.

    Expects `rows` sorted newest-first (rows[0] = latest session).
    """
    if not rows:
        return {
            "regime": "NO DATA",
            "bias": "neutral",
            "summary": "No breadth history available yet. Click Recompute to build from local bars.",
            "evolution": [],
        }

    cur = rows[0]
    d5 = rows[min(5, len(rows) - 1)]
    d10 = rows[min(10, len(rows) - 1)]

    r5 = _safe_float(cur.get("ratio_5d"))
    r10 = _safe_float(cur.get("ratio_10d"))
    r5_prev = _safe_float(d5.get("ratio_5d"))
    r10_prev = _safe_float(d5.get("ratio_10d"))

    p50 = _safe_float(cur.get("pct_above_50dma"))
    p50_5d = _safe_float(d5.get("pct_above_50dma"))
    p50_10d = _safe_float(d10.get("pct_above_50dma"))

    up_q = int(cur.get("up_25_q", 0))
    dn_q = int(cur.get("down_25_q", 0))
    dn_q_5d = int(d5.get("down_25_q", 0))

    up_34 = int(cur.get("up_13_34d", 0))
    dn_34 = int(cur.get("down_13_34d", 0))
    dn_34_5d = int(d5.get("down_13_34d", 0))

    up_m = int(cur.get("up_25_m", 0))
    dn_m = int(cur.get("down_25_m", 0))
    ext_atr = int(cur.get("ext_10x_atr", 0))

    # Classify evolving breadth regime
    if r5 >= 2.0 and r10 >= 1.15 and p50 >= 55.0 and up_q > dn_q:
        if p50 >= 75.0 or ext_atr >= 25:
            regime = "STRONG BULL — OVERBOUGHT / EXTENDED"
            bias = "caution"
            action = "Trend is strong, but elevated >50dma / 10x ATR extensions point to short-term digestion risk; avoid chasing extended breakouts."
        else:
            regime = "CONFIRMED BULL EXPANSION"
            bias = "bullish"
            action = "Primary thrust and secondary participation are both aligned bullish — prime environment for breakout and continuation setups."
    elif r5 >= 1.8 and (p50 < 55.0 or dn_q > up_q or dn_34 > up_34):
        regime = "BREADTH THRUST / EARLY RECOVERY"
        bias = "bullish"
        action = (
            "Short-term buying thrust is strong while medium-term damage is still healing. "
            "Points towards an active recovery swing — constructive for selective leaders, while watching for >50dma to reclaim 50%+ and Up 13% 34D to overtake Down 13% 34D."
        )
    elif r5 <= 0.5 and r10 <= 0.7 and p50 <= 30.0:
        regime = "DEEP WASH-OUT / OVERSOLD ZONE"
        bias = "caution"
        action = (
            "Broad selling pressure has pushed >50dma into washed-out territory (<30%). "
            "Stay defensive until a 4%+ upside thrust (>300–500 stocks) signals a tradable bounce."
        )
    elif r5 < 0.85 and r10 < 0.95:
        regime = "BEARISH / BROAD DISTRIBUTION"
        bias = "bearish"
        action = (
            "Both 5D and 10D ratios sit below 1.0 with sellers in control. "
            "Breakouts have high failure rates here — prioritize capital preservation and wait for 5D Ratio to reclaim >1.2."
        )
    elif r5 < 1.0 and r10 >= 1.1 and p50 >= 50.0:
        regime = "BULL PULLBACK / DIGESTION"
        bias = "caution"
        action = (
            "Short-term 5D momentum cooled below 1.0 inside a healthier 10D/50DMA backdrop. "
            "Watch whether Down 4%+ stays contained (<250) for a constructive pullback buy."
        )
    else:
        regime = "TRANSITIONAL / MIXED BREADTH"
        bias = "neutral"
        action = (
            "Breadth is neither in a clean thrust nor broad liquidation. "
            "Be selective and focus strictly on top relative-strength leaders."
        )

    # Build concise evolving narrative
    p50_delta_5d = p50 - p50_5d
    p50_dir = f"rose from {p50_5d:.1f}% to {p50:.1f}%" if p50_delta_5d > 1.0 else (
        f"fell from {p50_5d:.1f}% to {p50:.1f}%" if p50_delta_5d < -1.0 else f"held near {p50:.1f}%"
    )
    thrust_part = (
        f"Over the last 5 sessions, 5D Ratio shifted from {r5_prev:.2f} → {r5:.2f} "
        f"(10D Ratio: {r10_prev:.2f} → {r10:.2f}) while stocks >50dma {p50_dir}."
    )
    secondary_part = (
        f" Secondary internals show {up_q} Up 25%+ Qtr vs {dn_q} Down 25%+ Qtr "
        f"(Down Qtr {'easing from ' + str(dn_q_5d) if dn_q < dn_q_5d else 'expanding from ' + str(dn_q_5d)}), "
        f"and {up_34} Up vs {dn_34} Down 13%+ over 34D."
    )

    evolution = [
        {
            "label": "5D Ratio (Thrust)",
            "value": f"{r5:.2f}",
            "delta": f"5d ago: {r5_prev:.2f}",
            "tone": "bullish" if r5 >= 1.5 else ("bearish" if r5 < 0.85 else "neutral"),
        },
        {
            "label": "10D Ratio (Trend)",
            "value": f"{r10:.2f}",
            "delta": f"5d ago: {r10_prev:.2f}",
            "tone": "bullish" if r10 >= 1.15 else ("bearish" if r10 < 0.90 else "neutral"),
        },
        {
            "label": "% Above 50DMA",
            "value": f"{p50:.1f}%",
            "delta": f"{p50 - p50_5d:+.1f}% vs 5d · {p50 - p50_10d:+.1f}% vs 10d",
            "tone": "bullish" if p50 >= 50.0 else ("bearish" if p50 <= 32.0 else "caution"),
        },
        {
            "label": "Qtr / 34D Balance",
            "value": f"{up_q}:{dn_q} Q · {up_34}:{dn_34} 34D",
            "delta": f"1M 25%+: {up_m} up / {dn_m} dn · 10x ATR: {ext_atr}",
            "tone": "bullish" if (up_q > dn_q and up_34 > dn_34) else ("bearish" if dn_q > up_q * 2 else "caution"),
        },
    ]

    return {
        "regime": regime,
        "bias": bias,
        "summary": f"{thrust_part}{secondary_part} {action}",
        "evolution": evolution,
    }


def compute_breadth_from_local_bars(
    lookback_days: int = 120,
    min_price: float = 3.0,
    min_avg_vol: float = 100_000.0,
    movers_20pct_days: int = 30,
    bars_dir: Optional[Path] = None,
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute Stockbee Market Monitor daily breadth table + 20%-in-5D movers from local `data/bars/*.parquet`."""
    bars_dir = bars_dir if bars_dir is not None else (ROOT / "data" / "bars")
    out_cache = cache_path if cache_path is not None else BREADTH_CACHE_PATH
    if not bars_dir.exists():
        raise FileNotFoundError(f"Local bars directory not found: {bars_dir}")

    # Load ETF exclusion set if labels.py is available
    etf_set: set[str] = set()
    try:
        import labels
        labels.load()
        etf_set = set(labels._ETF_SET or set())
    except Exception:
        pass

    company_names = _load_company_names()

    spy_path = bars_dir / "SPY.parquet"
    if not spy_path.exists():
        raise FileNotFoundError(f"SPY.parquet not found in {bars_dir}")

    spy_df = pd.read_parquet(spy_path)
    if "date" in spy_df.columns:
        spy_dates = pd.to_datetime(spy_df["date"]).dt.strftime("%Y-%m-%d").tolist()
    else:
        spy_dates = pd.to_datetime(spy_df.index).strftime("%Y-%m-%d").tolist()

    # Keep enough history for 252d 52W H/L + 63d quarter + lookback_days
    need_tail = max(lookback_days + 260, movers_20pct_days + 10)
    spy_df = spy_df.tail(need_tail).copy()
    spy_dates = spy_dates[-len(spy_df):]
    date_to_idx = {d: i for i, d in enumerate(spy_dates)}
    n_dates = len(spy_dates)

    # SPY close series (used for 20%-in-5D overlay) + optional ^GSPC benchmark close
    spy_close_arr = pd.to_numeric(spy_df["close"], errors="coerce").to_numpy(dtype=np.float64)
    bench_label = "SPY"
    bench_close = spy_close_arr.copy()
    gspc_path = bars_dir / "^GSPC.parquet"
    if gspc_path.exists():
        try:
            gdf = pd.read_parquet(gspc_path).tail(need_tail)
            gd = pd.to_datetime(gdf["date"]).dt.strftime("%Y-%m-%d") if "date" in gdf.columns else pd.to_datetime(gdf.index).strftime("%Y-%m-%d")
            gmap = dict(zip(gd, pd.to_numeric(gdf["close"], errors="coerce")))
            bench_close = np.array([_safe_float(gmap.get(d), np.nan) for d in spy_dates], dtype=np.float64)
            bench_label = "S&P 500"
        except Exception:
            pass

    # Accumulator arrays across all dates
    acc_keys = [
        "universe", "up_4pct", "down_4pct",
        "up_25_q", "down_25_q", "up_25_m", "down_25_m",
        "up_50_m", "down_50_m", "up_13_34d", "down_13_34d",
        "ext_10x_atr", "above_50dma", "has_50dma",
        "advancing", "declining", "new_high_52w", "new_low_52w",
    ]
    acc = {k: np.zeros(n_dates, dtype=np.int32) for k in acc_keys}

    # 20%-in-5D movers accumulators (Price >= $5, prior 3 sessions each >= 100k shares excluding selected day)
    m20_enabled = n_dates > 5 and movers_20pct_days > 0
    m20_start = max(5, n_dates - movers_20pct_days) if m20_enabled else n_dates
    m20_win_start = max(0, m20_start - 5)
    m20_len = n_dates - m20_win_start
    m20_offset = m20_start - m20_win_start
    m20_tracked = np.zeros(n_dates, dtype=np.int32)
    m20_up: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(m20_start, n_dates)}
    m20_down: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(m20_start, n_dates)}

    parquet_files = sorted(bars_dir.glob("*.parquet"))
    for p in parquet_files:
        sym = p.stem.upper()
        if sym in etf_set or "=" in sym or "^" in sym or (len(sym) == 5 and sym.endswith("XXX")):
            continue
        try:
            df = pd.read_parquet(p, columns=["date", "high", "low", "close", "volume"])
        except Exception:
            try:
                df = pd.read_parquet(p)
            except Exception:
                continue
        if df is None or len(df) < 6:
            continue

        df = df.tail(need_tail)
        if "date" in df.columns:
            dates_str = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d").to_numpy()
        else:
            dates_str = pd.to_datetime(df.index).strftime("%Y-%m-%d").to_numpy()

        idx = np.array([date_to_idx.get(d, -1) for d in dates_str], dtype=np.int32)
        valid_mask = idx >= 0
        if valid_mask.sum() < 6:
            continue

        idx = idx[valid_mask]
        c = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
        h = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
        l = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
        v = pd.to_numeric(df["volume"], errors="coerce").to_numpy(dtype=np.float64)[valid_mask]
        n = len(c)

        # 20% in 5 trading days scan (requires only >= 6 aligned sessions)
        if m20_enabled and sym != "SPY":
            m20_mask = idx >= m20_win_start
            if np.any(m20_mask):
                rel_idx = idx[m20_mask] - m20_win_start
                c_al = np.full(m20_len, np.nan, dtype=np.float64)
                v_al = np.full(m20_len, np.nan, dtype=np.float64)
                c_al[rel_idx] = c[m20_mask]
                v_al[rel_idx] = v[m20_mask]

                c_now = c_al[m20_offset:]
                c_5d = c_al[m20_offset - 5 : m20_len - 5]
                v1 = v_al[m20_offset - 1 : m20_len - 1]
                v2 = v_al[m20_offset - 2 : m20_len - 2]
                v3 = v_al[m20_offset - 3 : m20_len - 3]
                min_v3 = np.minimum(v1, np.minimum(v2, v3))

                valid_20 = (
                    np.isfinite(c_now)
                    & (c_now >= 5.0)
                    & np.isfinite(c_5d)
                    & (c_5d > 0.0)
                    & np.isfinite(v1)
                    & np.isfinite(v2)
                    & np.isfinite(v3)
                    & (min_v3 >= 100_000.0)
                )
                if np.any(valid_20):
                    m20_tracked[m20_start:][valid_20] += 1
                    gains = np.where(valid_20, ((c_now / c_5d) - 1.0) * 100.0, np.nan)
                    hits = np.flatnonzero(valid_20 & ((gains >= 20.0) | (gains <= -20.0)))
                    for k in hits:
                        sess_idx = m20_start + int(k)
                        gain_val = float(gains[k])
                        item = {
                            "symbol": sym,
                            "company": company_names.get(sym, ""),
                            "price": round(float(c_now[k]), 3),
                            "price_5d_ago": round(float(c_5d[k]), 3),
                            "gain_5d_pct": round(gain_val, 2),
                            "prior_3d_min_vol": int(round(float(min_v3[k]))),
                        }
                        if gain_val >= 20.0:
                            m20_up[sess_idx].append(item)
                        else:
                            m20_down[sess_idx].append(item)

        if n < 65:
            continue

        # Vectorized rolling indicators via pandas Series (fast C loops)
        cs = pd.Series(c)
        vs = pd.Series(v)
        avg_vol_20 = vs.rolling(20, min_periods=10).mean().to_numpy()
        sma50 = cs.rolling(50, min_periods=50).mean().to_numpy()

        prev_c = np.empty(n, dtype=np.float64)
        prev_c[0] = np.nan
        prev_c[1:] = c[:-1]

        # True Range & ATR(14)
        tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
        atr14 = pd.Series(tr).rolling(14, min_periods=14).mean().to_numpy()

        # Liquid stock eligibility mask per day
        elig = np.isfinite(c) & (c >= min_price) & np.isfinite(avg_vol_20) & (avg_vol_20 >= min_avg_vol)
        if not np.any(elig):
            continue

        # 1D change
        ret_1d = np.where((prev_c > 0) & np.isfinite(prev_c), (c / prev_c) - 1.0, np.nan)
        # Multi-period returns (21d month, 34d, 63d quarter)
        c_21 = cs.shift(21).to_numpy()
        c_34 = cs.shift(34).to_numpy()
        c_63 = cs.shift(63).to_numpy()
        ret_21 = np.where((c_21 > 0) & np.isfinite(c_21), (c / c_21) - 1.0, np.nan)
        ret_34 = np.where((c_34 > 0) & np.isfinite(c_34), (c / c_34) - 1.0, np.nan)
        ret_63 = np.where((c_63 > 0) & np.isfinite(c_63), (c / c_63) - 1.0, np.nan)

        # 52W High / Low (252 trading days)
        hi_252 = pd.Series(h).rolling(252, min_periods=200).max().to_numpy()
        lo_252 = pd.Series(l).rolling(252, min_periods=200).min().to_numpy()

        # Accumulate counts on eligible days
        e_idx = idx[elig]
        acc["universe"][e_idx] += 1
        acc["up_4pct"][idx[elig & (ret_1d >= 0.04)]] += 1
        acc["down_4pct"][idx[elig & (ret_1d <= -0.04)]] += 1
        acc["advancing"][idx[elig & (ret_1d > 0.0)]] += 1
        acc["declining"][idx[elig & (ret_1d < 0.0)]] += 1

        acc["up_25_q"][idx[elig & (ret_63 >= 0.25)]] += 1
        acc["down_25_q"][idx[elig & (ret_63 <= -0.25)]] += 1
        acc["up_25_m"][idx[elig & (ret_21 >= 0.25)]] += 1
        acc["down_25_m"][idx[elig & (ret_21 <= -0.25)]] += 1
        acc["up_50_m"][idx[elig & (ret_21 >= 0.50)]] += 1
        acc["down_50_m"][idx[elig & (ret_21 <= -0.50)]] += 1
        acc["up_13_34d"][idx[elig & (ret_34 >= 0.13)]] += 1
        acc["down_13_34d"][idx[elig & (ret_34 <= -0.13)]] += 1

        has50 = elig & np.isfinite(sma50)
        acc["has_50dma"][idx[has50]] += 1
        acc["above_50dma"][idx[has50 & (c > sma50)]] += 1
        acc["ext_10x_atr"][idx[has50 & np.isfinite(atr14) & (atr14 > 0) & ((c - sma50) >= 10.0 * atr14)]] += 1

        acc["new_high_52w"][idx[elig & np.isfinite(hi_252) & (h >= hi_252)]] += 1
        acc["new_low_52w"][idx[elig & np.isfinite(lo_252) & (l <= lo_252)]] += 1

    # Compute 5D & 10D Ratios
    up4_s = pd.Series(acc["up_4pct"], dtype=np.float64)
    dn4_s = pd.Series(acc["down_4pct"], dtype=np.float64)
    r5 = (up4_s.rolling(5, min_periods=1).sum() / dn4_s.rolling(5, min_periods=1).sum().clip(lower=1.0)).to_numpy()
    r10 = (up4_s.rolling(10, min_periods=1).sum() / dn4_s.rolling(10, min_periods=1).sum().clip(lower=1.0)).to_numpy()

    start_i = max(0, n_dates - lookback_days)
    rows: List[Dict[str, Any]] = []
    for i in range(n_dates - 1, start_i - 1, -1):
        univ = int(acc["universe"][i])
        if univ < 200:
            continue
        has50 = int(acc["has_50dma"][i])
        pct50 = round(100.0 * int(acc["above_50dma"][i]) / has50, 1) if has50 > 0 else 0.0
        rows.append({
            "date": spy_dates[i],
            "up_4pct": int(acc["up_4pct"][i]),
            "down_4pct": int(acc["down_4pct"][i]),
            "ratio_5d": round(float(r5[i]), 2),
            "ratio_10d": round(float(r10[i]), 2),
            "up_25_q": int(acc["up_25_q"][i]),
            "down_25_q": int(acc["down_25_q"][i]),
            "up_25_m": int(acc["up_25_m"][i]),
            "down_25_m": int(acc["down_25_m"][i]),
            "up_50_m": int(acc["up_50_m"][i]),
            "down_50_m": int(acc["down_50_m"][i]),
            "up_13_34d": int(acc["up_13_34d"][i]),
            "down_13_34d": int(acc["down_13_34d"][i]),
            "ext_10x_atr": int(acc["ext_10x_atr"][i]),
            "pct_above_50dma": pct50,
            "universe_size": univ,
            "spx_close": round(float(bench_close[i]), 2) if np.isfinite(bench_close[i]) else None,
            "advancing": int(acc["advancing"][i]),
            "declining": int(acc["declining"][i]),
            "new_high_52w": int(acc["new_high_52w"][i]),
            "new_low_52w": int(acc["new_low_52w"][i]),
        })

    movers_sessions: List[Dict[str, Any]] = []
    if m20_enabled:
        for i in range(m20_start, n_dates):
            up_list = m20_up.get(i, [])
            down_list = m20_down.get(i, [])
            if int(m20_tracked[i]) == 0 and not up_list and not down_list:
                continue
            movers_sessions.append({
                "date": spy_dates[i],
                "compare_date": spy_dates[i - 5],
                "spy_close": round(float(spy_close_arr[i]), 3) if np.isfinite(spy_close_arr[i]) else None,
                "tracked_count": int(m20_tracked[i]),
                "up_count": len(up_list),
                "down_count": len(down_list),
                "up_movers": sorted(up_list, key=lambda x: (-x["gain_5d_pct"], x["symbol"])),
                "down_movers": sorted(down_list, key=lambda x: (x["gain_5d_pct"], x["symbol"])),
            })

    payload = {
        "latest_date": rows[0]["date"] if rows else (movers_sessions[-1]["date"] if movers_sessions else None),
        "bench_label": bench_label,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(rows),
        "rows": rows,
        "interpretation": interpret_breadth_state(rows),
        "movers_20pct": {
            "min_price": 5.0,
            "min_prior_3d_vol": 100000,
            "window_days": 5,
            "sessions": movers_sessions,
        },
    }

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    out_cache.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_breadth_data(force_recompute: bool = False) -> Dict[str, Any]:
    """Load cached breadth JSON; recompute from local bars if requested or stale vs SPY.parquet."""
    global _BREADTH_MEM
    with _BREADTH_LOCK:
        bars_dir = ROOT / "data" / "bars"
        spy_path = bars_dir / "SPY.parquet"
        has_local_bars = spy_path.exists()

        def _has_movers(d: Optional[Dict[str, Any]]) -> bool:
            return bool(d and isinstance(d.get("movers_20pct"), dict) and d["movers_20pct"].get("sessions"))

        if not force_recompute and _BREADTH_MEM is not None:
            if (not has_local_bars or not BREADTH_CACHE_PATH.exists()) and _has_movers(_BREADTH_MEM):
                return _BREADTH_MEM
            if BREADTH_CACHE_PATH.exists() and BREADTH_CACHE_PATH.stat().st_mtime >= spy_path.stat().st_mtime and _has_movers(_BREADTH_MEM):
                return _BREADTH_MEM

        if not force_recompute and BREADTH_CACHE_PATH.exists():
            is_fresh = (not has_local_bars) or (BREADTH_CACHE_PATH.stat().st_mtime >= spy_path.stat().st_mtime)
            if is_fresh:
                try:
                    cached = json.loads(BREADTH_CACHE_PATH.read_text(encoding="utf-8"))
                    if cached and cached.get("rows") and (_has_movers(cached) or not has_local_bars):
                        cached["interpretation"] = interpret_breadth_state(cached["rows"])
                        _BREADTH_MEM = cached
                        return _BREADTH_MEM
                except Exception:
                    pass

        if has_local_bars:
            payload = compute_breadth_from_local_bars(lookback_days=90)
            _BREADTH_MEM = payload
            return _BREADTH_MEM

        if BREADTH_CACHE_PATH.exists():
            cached = json.loads(BREADTH_CACHE_PATH.read_text(encoding="utf-8"))
            cached["interpretation"] = interpret_breadth_state(cached.get("rows", []))
            _BREADTH_MEM = cached
            return _BREADTH_MEM

        return {
            "latest_date": None,
            "bench_label": "SPY",
            "count": 0,
            "rows": [],
            "interpretation": interpret_breadth_state([]),
            "movers_20pct": {"min_price": 5.0, "min_prior_3d_vol": 100000, "window_days": 5, "sessions": []},
        }
