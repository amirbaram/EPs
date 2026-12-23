"""Causal multi-timeframe TrendLab swing pivot zone builder for Bookmap edge analysis.

Uses `swing_pivots.detect_swing_pivots` (strictly zero-lookahead Directional-Change engine)
to convert confirmed swing highs/lows across `5m`, `15m`, `1h`, `4h`, and `1D` into standard
Bookmap zone dicts compatible with `ZoneReactionTracker`.

Strict causality guarantees:
- Bars are filtered by `bar_close_ns <= session_end_ns` before running `detect_swing_pivots`
  so no post-session price action ever affects ATR, `eq_tol`, or pivot confirmation.
- Only `confirmed_pivots` are used (never `developing_pivot`).
- Each pivot becomes active strictly at `avail_ns = conf_bar_open_ns + tf_ns` (or `21:00 UTC`
  for date-only daily bars so today's developing daily bar is never treated as closed mid-day).
- Prior touch count (`FRESH` vs `TESTED`) counts strictly closed bars before `max(avail_ns, session_start_ns)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

import swing_pivots as sp
from .config import DATA_DIR, InstrumentSpec

CACHE_DIR = DATA_DIR / "live_charts_cache"
DEFAULT_PIVOT_TFS: Tuple[str, ...] = ("5m", "15m", "1h", "4h", "1D")
DEFAULT_TOL_TICKS_BY_TF: Dict[str, int] = {
    "1m": 3,
    "2m": 3,
    "5m": 4,
    "15m": 5,
    "1h": 6,
    "4h": 8,
    "1D": 10,
    "1W": 12,
}
DEFAULT_MAX_PIVOTS_BY_TF: Dict[str, int] = {
    "1m": 30,
    "2m": 30,
    "5m": 40,
    "15m": 35,
    "1h": 30,
    "4h": 25,
    "1D": 20,
    "1W": 15,
}
_RESAMPLE_RULES: Dict[str, str] = {
    "15m": "15min",
    "1h": "1h",
    "4h": "4h",
}
_FALLBACK_SOURCES: Dict[str, Tuple[str, ...]] = {
    "15m": ("5m",),
    "1h": ("15m", "5m"),
    "4h": ("1h", "15m", "5m"),
}
_RTH_CLOSE_OFFSET_NS = 21 * 3600 * 1_000_000_000  # 21:00 UTC conservative close for date-only 1D bars


def _norm_sym(symbol: str) -> str:
    return str(symbol or "").strip().upper().lstrip("/").replace("/", "_")


def _clean_ohlcv_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    work = df.rename(columns={c: str(c).lower() for c in df.columns}).copy()
    if not isinstance(work.index, pd.DatetimeIndex):
        if "time" in work.columns:
            t_s = pd.to_numeric(work["time"], errors="coerce")
            work = work[t_s.notna()].copy()
            work.index = pd.to_datetime(t_s.loc[work.index], unit="s", utc=True)
        else:
            return pd.DataFrame()
    elif work.index.tz is None:
        work.index = work.index.tz_localize("UTC")
    else:
        work.index = work.index.tz_convert("UTC")

    for col in ("open", "high", "low", "close"):
        if col not in work.columns:
            return pd.DataFrame()
        work[col] = pd.to_numeric(work[col], errors="coerce")
    if "volume" not in work.columns:
        work["volume"] = 0.0
    else:
        work["volume"] = pd.to_numeric(work["volume"], errors="coerce").fillna(0.0)

    work = work[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "high", "low", "close"])
    work = work[~work.index.duplicated(keep="last")].sort_index()
    return work


def load_ohlcv_for_tf(symbol: str, tf: str, cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Load cached UTC OHLCV bars for `symbol`/`tf`, with clean resampling & datastore fallback."""
    sym = _norm_sym(symbol)
    root = Path(cache_dir)
    direct = root / f"{sym}_{tf}.parquet"
    if direct.exists():
        try:
            df = _clean_ohlcv_df(pd.read_parquet(direct))
            if not df.empty:
                return df
        except Exception:
            pass

    if tf == "1D":
        try:
            import datastore

            raw = datastore.load_bars(sym)
            if raw is not None and not raw.empty:
                df = _clean_ohlcv_df(raw)
                if not df.empty:
                    return df
        except Exception:
            pass

    rule = _RESAMPLE_RULES.get(tf)
    if rule:
        for src_tf in _FALLBACK_SOURCES.get(tf, ()):
            src_path = root / f"{sym}_{src_tf}.parquet"
            if not src_path.exists():
                continue
            try:
                src_df = _clean_ohlcv_df(pd.read_parquet(src_path))
                if len(src_df) < 10:
                    continue
                res = (
                    src_df.resample(rule, label="left", closed="left")
                    .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
                    .dropna(subset=["open", "high", "low", "close"])
                )
                if not res.empty:
                    return res
            except Exception:
                continue
    return pd.DataFrame()


def _bar_close_ns(index: pd.DatetimeIndex, tf: str) -> List[int]:
    tf_ns = int(sp.tf_to_seconds(tf) * 1e9)
    open_ns = index.as_unit("ns").asi8
    if tf == "1D" and sp._is_date_only_index(index):
        return [int(t) + _RTH_CLOSE_OFFSET_NS for t in open_ns]
    return [int(t) + tf_ns for t in open_ns]


def build_causal_trendlab_pivot_zones(
    symbol: str,
    spec: InstrumentSpec,
    session_start_ns: int,
    session_end_ns: int,
    pivot_tfs: Sequence[str] = DEFAULT_PIVOT_TFS,
    tol_mult: float = 1.0,
    theta: Optional[float] = None,
    cache_dir: Path = CACHE_DIR,
    dfs_by_tf: Optional[Dict[str, pd.DataFrame]] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    """Build strictly causal TrendLab pivot zones split into `(pre_active, pending, counts_by_tf)`."""
    sym = _norm_sym(symbol)
    pre_active: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    counts_by_tf: Dict[str, int] = {}
    mt = float(spec.min_tick)
    dec = int(spec.price_decimals)
    eff_tol_mult = max(0.25, float(tol_mult or 1.0))

    for tf in pivot_tfs:
        raw_df = (dfs_by_tf.get(tf) if dfs_by_tf is not None else None)
        df = _clean_ohlcv_df(raw_df) if raw_df is not None else load_ohlcv_for_tf(sym, tf, cache_dir=cache_dir)
        if len(df) < 20:
            counts_by_tf[tf] = 0
            continue

        close_ns_all = _bar_close_ns(df.index, tf)
        keep_mask = [c_ns <= int(session_end_ns) for c_ns in close_ns_all]
        df_causal = df.loc[keep_mask]
        if len(df_causal) < 20:
            counts_by_tf[tf] = 0
            continue

        close_ns = [c_ns for c_ns, keep in zip(close_ns_all, keep_mask) if keep]
        highs = df_causal["high"].to_numpy(dtype=float)
        lows = df_causal["low"].to_numpy(dtype=float)

        res = sp.detect_swing_pivots(df_causal, tf=tf, theta=theta)
        base_tol_ticks = DEFAULT_TOL_TICKS_BY_TF.get(tf, 6)
        eff_tol_ticks = max(1, int(round(base_tol_ticks * eff_tol_mult)))
        tol_px = eff_tol_ticks * mt
        max_keep = DEFAULT_MAX_PIVOTS_BY_TF.get(tf, 30)

        candidates: List[Dict[str, Any]] = []
        for p in res.confirmed_pivots:
            if p.conf_bar < 0 or p.conf_bar >= len(close_ns):
                continue
            avail_ns = close_ns[p.conf_bar]
            if avail_ns > int(session_end_ns):
                continue

            # Causal prior touches on strictly closed bars before max(avail_ns, session_start_ns)
            cutoff_ns = max(avail_ns, int(session_start_ns))
            p_lo = float(p.price) - tol_px
            p_hi = float(p.price) + tol_px
            prior_touches = 0
            for bi in range(p.bar + 1, len(close_ns)):
                if close_ns[bi] > cutoff_ns:
                    break
                if lows[bi] <= p_hi and highs[bi] >= p_lo:
                    prior_touches += 1

            freshness = "FRESH" if prior_touches == 0 else "TESTED"
            f_tag = "F" if freshness == "FRESH" else f"T{prior_touches}"
            px_r = round(float(p.price), dec)
            piv_ts = df_causal.index[p.bar]
            dt_mmdd = piv_ts.strftime("%m/%d")
            dt_iso = piv_ts.strftime("%Y-%m-%d" if tf in ("1D", "1W") else "%Y-%m-%d %H:%M")
            candidates.append({
                "id": f"tl_{tf}_{p.bar}_{'H' if p.is_high else 'L'}",
                "symbol": sym,
                "label": f"TL {tf} {p.tag} {dt_mmdd} ({f_tag})",
                "low": px_r,
                "high": px_r,
                "mid": px_r,
                "color": "#f43f5e" if p.is_high else "#10b981",
                "kind": f"pivot_{tf}",
                "pivot_tf": tf,
                "pivot_side": "HIGH" if p.is_high else "LOW",
                "pivot_tag": str(p.tag),
                "pivot_date": dt_iso,
                "pivot_freshness": freshness,
                "prior_touches": int(prior_touches),
                "available_ts_ns": int(avail_ns),
                "pivot_bar": int(p.bar),
                "enabled": True,
                "alert": True,
                "tol_ticks": eff_tol_ticks,
            })

        # Deduplicate same-TF / same-side pivots within 2 ticks (keep newer/fresher), then keep most recent max_keep
        deduped: List[Dict[str, Any]] = []
        for z in sorted(candidates, key=lambda item: item["pivot_bar"], reverse=True):
            if any(
                d["pivot_side"] == z["pivot_side"] and abs(d["mid"] - z["mid"]) <= 2.0 * mt + 1e-9
                for d in deduped
            ):
                continue
            deduped.append(z)
            if len(deduped) >= max_keep:
                break

        deduped.sort(key=lambda item: item["available_ts_ns"])
        counts_by_tf[tf] = len(deduped)
        for z in deduped:
            if z["available_ts_ns"] <= int(session_start_ns):
                pre_active.append(z)
            else:
                pending.append(z)

    pending.sort(key=lambda item: item["available_ts_ns"])
    return pre_active, pending, counts_by_tf
