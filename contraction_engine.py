#!/usr/bin/env python3
"""contraction_engine.py — Production Long-Horizon Volatility Contraction Engine.

Implements the frozen IS-calibrated Study 1B Long-Horizon Ridge ranker (`S_LH_Ridge`)
with zero `.pkl` model files and zero ML runtime dependencies (pure NumPy/Pandas plus
read-only causal swing pivots from `trendlab.pivots_conf`).

Key design invariants:
- Strictly causal: bar `t` uses only data `<= t` (`p_conf <= n - 1`).
- Anti-buyout-pin gate: hard-zeros ONLY true buyout cash-pins
  (`rng10_pct < 1.5%` and `atr14_pct < 0.8%` -> `contraction_tier = "Pinned"`),
  while normal low-ADR stocks/ETFs (`1.0%-2.5%`) retain real contraction scores.
- Pre-breakout gate: live expansion / Marubozu / >2.2 ATR extended bars are
  soft-capped at `<= 15.0`.
- Also provides causal Bollinger/Keltner Squeeze and TrendLab OLS Envelope
  chart overlays plus a parquet snapshot cache (`data/simulations/contraction_snapshot.parquet`).
"""
from __future__ import annotations

import concurrent.futures
import math
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
import datastore
import trendlab

EPS = 1e-9
MAX_LOOKBACK_BARS = 450

# Exact frozen In-Sample (2017-2022) Study 1B Ridge ranker constants
FROZEN_RIDGE_COLS = ("f_bbw", "f_vpr", "f_sqz", "f_geom", "f_vol", "f_rib", "f_chop")
FROZEN_MEANS = np.array(
    [0.497834, 0.446763, 0.174301, 0.567129, 0.531931, 0.840482, 0.214865],
    dtype=np.float64,
)
FROZEN_STDS = np.array(
    [0.291918, 0.284380, 0.272403, 0.207608, 0.299024, 0.200344, 0.272699],
    dtype=np.float64,
)
FROZEN_COEFS = np.array(
    [0.298074, 0.415690, -0.023214, 0.103696, 0.233357, -0.088444, -0.096541],
    dtype=np.float64,
)
FROZEN_Q01 = -1.430042
FROZEN_Q99 = 1.468681

SNAPSHOT_PATH = Path(config.DATA_DIR) / "simulations" / "contraction_snapshot.parquet"

CONTRACTION_COLS = [
    "contraction_score",
    "contraction_tier",
    "squeeze_bars",
    "squeeze_ratio",
    "bbw_pct_125",
    "vpr_252",
    "vol_pct_60",
    "ols_env_ratio",
    "accum_score",
    "is_buyout_pin",
]


# ---------------------------------------------------------------------------
# Causal Math & Volatility Primitives
# ---------------------------------------------------------------------------

def _wilder_rma(arr: np.ndarray, length: int) -> np.ndarray:
    """Wilder's RMA (alpha = 1 / length), matching `dc_contractions` and Study 1."""
    n = len(arr)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return out
    alpha = 1.0 / float(length)
    valid_idx = np.flatnonzero(np.isfinite(arr))
    if len(valid_idx) == 0:
        return out
    first = int(valid_idx[0])
    out[first] = float(arr[first])
    for i in range(first + 1, n):
        val = arr[i]
        out[i] = alpha * float(val) + (1.0 - alpha) * out[i - 1] if np.isfinite(val) else out[i - 1]
    return out


def _ramp(val: np.ndarray | float, lo: float, hi: float, invert: bool = False) -> np.ndarray | float:
    """Linear ramp mapping lo -> 0.0 and hi -> 1.0 (inverted when `invert=True`)."""
    span = hi - lo
    if span == 0:
        return np.zeros_like(val, dtype=np.float64) if isinstance(val, np.ndarray) else 0.0
    x = (np.asarray(val, dtype=np.float64) - lo) / span
    if invert:
        x = 1.0 - x
    clipped = np.clip(x, 0.0, 1.0)
    if isinstance(val, np.ndarray):
        return np.where(np.isfinite(val), clipped, 0.0)
    return float(clipped) if np.isfinite(val) else 0.0


def _yang_zhang_vol(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    window: int,
) -> np.ndarray:
    """Yang-Zhang drift- and overnight-gap-independent volatility estimator."""
    n = len(c)
    if n < 2 or window < 2:
        return np.full(n, np.nan, dtype=np.float64)
    c_prev = np.empty(n, dtype=np.float64)
    c_prev[0] = np.nan
    c_prev[1:] = c[:-1]

    with np.errstate(divide="ignore", invalid="ignore"):
        r_o = np.log(o / c_prev)
        r_c = np.log(c / o)
        rs_term = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)

    min_p = max(2, min(window, max(3, window // 2)))
    s_o2 = pd.Series(r_o).rolling(window, min_periods=min_p).var(ddof=1).to_numpy(dtype=np.float64)
    s_c2 = pd.Series(r_c).rolling(window, min_periods=min_p).var(ddof=1).to_numpy(dtype=np.float64)
    s_rs2 = pd.Series(rs_term).rolling(window, min_periods=min_p).mean().to_numpy(dtype=np.float64)

    k = 0.34 / (1.34 + float(window + 1) / float(window - 1))
    yz_var = s_o2 + k * s_c2 + (1.0 - k) * np.maximum(s_rs2, 0.0)
    return np.sqrt(np.maximum(yz_var, 0.0))


def _last_percentile_rank(arr: np.ndarray, window: int, min_periods: int = 20) -> float:
    """Strictly causal empirical percentile rank [0, 1] for the final element only."""
    n = len(arr)
    if n < min_periods:
        return float("nan")
    cur = arr[-1]
    if not np.isfinite(cur):
        return float("nan")
    win = arr[max(0, n - window) : n]
    finite = win[np.isfinite(win)]
    if len(finite) < min_periods:
        return float("nan")
    return float(np.mean(finite <= cur))


def _prepare_clean_ohlcv(df_in: pd.DataFrame, max_bars: Optional[int] = None) -> pd.DataFrame:
    """Return sorted, deduplicated OHLCV DataFrame optionally sliced to trailing `max_bars`."""
    df = df_in.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.index = df.index.normalize()
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    if max_bars is not None and len(df) > max_bars:
        df = df.iloc[-max_bars:]
    return df


def _latest_trendlab_ols_env(
    df: pd.DataFrame,
    h: np.ndarray,
    l: np.ndarray,
) -> Tuple[float, Optional[Tuple[float, float, float, float, int]]]:
    """Compute strictly causal 35-bar TrendLab OLS envelope width ratio at the last bar.

    Returns `(width_ratio, ols_params)` where `ols_params = (hs, hi_b, ls, li_b, t0_idx)`
    when >= 2 confirmed high pivots and >= 2 confirmed low pivots fall inside `[n-1-35, n-1]`,
    else `(fallback_ratio, None)` matching `study_contractions_v1._trendlab_causal_envelopes`.
    """
    n = len(df)
    if n < 21:
        return float("nan"), None

    last_i = n - 1
    win_start = last_i - 35
    h_win: List[Tuple[int, float]] = []
    l_win: List[Tuple[int, float]] = []

    try:
        p_idx, p_price, p_type, _p_tag, p_conf = trendlab.pivots_conf(df)
        hi_pts: List[Tuple[int, float]] = []
        lo_pts: List[Tuple[int, float]] = []
        for idx, price, ptype, conf in zip(p_idx, p_price, p_type, p_conf):
            if int(conf) <= last_i:
                if ptype == trendlab.PIVOT_HIGH:
                    hi_pts.append((int(idx), float(price)))
                else:
                    lo_pts.append((int(idx), float(price)))
        h_win = [(ix, pr) for ix, pr in hi_pts[-12:] if ix >= win_start]
        l_win = [(ix, pr) for ix, pr in lo_pts[-12:] if ix >= win_start]
    except Exception:
        h_win, l_win = [], []

    if len(h_win) >= 2 and len(l_win) >= 2:
        hx = np.array([x for x, _ in h_win], dtype=np.float64)
        hp = np.array([p for _, p in h_win], dtype=np.float64)
        lx = np.array([x for x, _ in l_win], dtype=np.float64)
        lp = np.array([p for _, p in l_win], dtype=np.float64)
        hs, hi_b = np.polyfit(hx, hp, 1)
        ls, li_b = np.polyfit(lx, lp, 1)
        t0 = float(min(hx[0], lx[0]))
        w_start = (hs * t0 + hi_b) - (ls * t0 + li_b)
        w_now = (hs * float(last_i) + hi_b) - (ls * float(last_i) + li_b)
        if w_start > EPS and w_now >= 0:
            ratio = float(np.clip(w_now / w_start, 0.0, 3.0))
            return ratio, (float(hs), float(hi_b), float(ls), float(li_b), int(t0))

    # 20-bar split raw highs/lows fallback matching study_contractions_v1.py lines 392-403
    w0_hi = float(np.max(h[last_i - 19 : last_i - 9]))
    w0_lo = float(np.min(l[last_i - 19 : last_i - 9]))
    w1_hi = float(np.max(h[last_i - 9 : last_i + 1]))
    w1_lo = float(np.min(l[last_i - 9 : last_i + 1]))
    w_start = w0_hi - w0_lo
    w_now = w1_hi - w1_lo
    if w_start > EPS:
        return float(np.clip(w_now / w_start, 0.0, 3.0)), None
    return float("nan"), None


# ---------------------------------------------------------------------------
# Public Scoring & Overlay API
# ---------------------------------------------------------------------------

def classify_contraction_tier(score: Optional[float], is_buyout_pin: bool) -> str:
    """Map contraction score and pin flag into human-readable tier label."""
    if is_buyout_pin:
        return "Pinned"
    if score is None or not np.isfinite(score):
        return "Loose"
    val = float(score)
    if val >= 80.0:
        return "Coil A+"
    if val >= 65.0:
        return "Coiling"
    if val >= 50.0:
        return "Tightening"
    return "Loose"


def _empty_contraction_result() -> Dict[str, Any]:
    return {
        "contraction_score": None,
        "contraction_tier": "Loose",
        "squeeze_bars": 0,
        "squeeze_ratio": None,
        "bbw_pct_125": None,
        "vpr_252": None,
        "vol_pct_60": None,
        "ols_env_ratio": None,
        "accum_score": None,
        "is_buyout_pin": False,
        "pre_bo_gate": False,
    }


def compute_latest_contraction(df_in: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Compute strictly causal Study 1B `S_LH_Ridge` contraction & accumulation metrics.

    Operates on trailing bars (up to 450 bars) of a single symbol's daily OHLCV DataFrame.
    Never looks past `df_in.index[-1]`.
    """
    if df_in is None or len(df_in) < 30:
        return _empty_contraction_result()

    df = _prepare_clean_ohlcv(df_in, max_bars=MAX_LOOKBACK_BARS)
    n = len(df)
    if n < 30:
        return _empty_contraction_result()

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64) if "open" in df.columns else c.copy()
    v = df["volume"].to_numpy(dtype=np.float64) if "volume" in df.columns else np.zeros(n, dtype=np.float64)

    bad_c = (c <= 0) | ~np.isfinite(c)
    if bad_c[-1] or (h[-1] <= 0) or (l[-1] <= 0):
        return _empty_contraction_result()
    o = np.where((o <= 0) | ~np.isfinite(o), c, o)

    c_prev = np.empty(n, dtype=np.float64)
    c_prev[0] = c[0]
    c_prev[1:] = c[:-1]

    bar_rng = np.maximum(h - l, 0.0)
    tr = np.maximum(bar_rng, np.maximum(np.abs(h - c_prev), np.abs(l - c_prev)))
    tr[0] = bar_rng[0]

    atr14 = _wilder_rma(tr, 14)
    atr20 = _wilder_rma(tr, 20)
    atr14_last = atr14[-1]
    atr20_last = atr20[-1]
    atr14_pct = (atr14_last / c[-1] * 100.0) if (np.isfinite(atr14_last) and c[-1] > 0) else float("nan")

    hi10 = float(np.max(h[-min(10, n) :]))
    lo10 = float(np.min(l[-min(10, n) :]))
    rng10_pct = ((hi10 - lo10) / c[-1] * 100.0) if c[-1] > 0 else float("nan")
    adr10_pct = float(np.mean(bar_rng[-min(10, n) :] / np.maximum(c[-min(10, n) :], EPS) * 100.0))

    if n >= 15:
        gap_win_o = o[-min(60, n) : -4]
        gap_win_cp = c_prev[-min(60, n) : -4]
        with np.errstate(divide="ignore", invalid="ignore"):
            gaps_pct = (gap_win_o / np.maximum(gap_win_cp, EPS) - 1.0) * 100.0
        finite_gaps = gaps_pct[np.isfinite(gaps_pct)]
        max_buyout_gap = float(np.max(finite_gaps)) if len(finite_gaps) > 0 else 0.0
    else:
        max_buyout_gap = 0.0

    is_classic_pin = (
        np.isfinite(rng10_pct) and np.isfinite(atr14_pct) and (rng10_pct < 1.5) and (atr14_pct < 0.8)
    )
    is_recent_flatline_pin = (
        np.isfinite(rng10_pct) and np.isfinite(adr10_pct) and (rng10_pct < 2.0) and (adr10_pct < 0.90)
    )
    is_post_gap_deal_pin = (
        np.isfinite(max_buyout_gap)
        and np.isfinite(adr10_pct)
        and np.isfinite(rng10_pct)
        and (max_buyout_gap >= 25.0)
        and (adr10_pct < 1.5)
        and (rng10_pct < 3.5)
    )
    is_buyout_pin = bool(is_classic_pin or is_recent_flatline_pin or is_post_gap_deal_pin)

    # Last-bar Marubozu check matching study_contractions_v1.py lines 476-478
    bar_body_last = abs(float(c[-1] - o[-1]))
    close_pos_last = (float(c[-1] - l[-1]) / bar_rng[-1]) if bar_rng[-1] > EPS else 0.5
    is_maru = bool(
        (bar_rng[-1] > EPS)
        and (bar_body_last >= 0.65 * bar_rng[-1])
        and (((close_pos_last <= 0.18) and (l[-1] < l[-2])) or ((close_pos_last >= 0.82) and (h[-1] > h[-2])))
    )

    # Realized volatility & VoV
    yz_vol_5 = _yang_zhang_vol(o, h, l, c, 5)
    vpr_yz_252 = _last_percentile_rank(yz_vol_5, 252, min_periods=40)

    log_tr_10 = np.log(np.maximum(tr[-min(10, n) :], 1e-6))
    vov_10 = float(np.std(log_tr_10, ddof=1)) if len(log_tr_10) >= 5 else float("nan")

    # BB / KC Squeeze & BBW 6M percentile
    cs = pd.Series(c)
    sma20 = cs.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    std20 = cs.rolling(20, min_periods=10).std(ddof=0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        bbw_20 = np.where(sma20 > EPS, 4.0 * std20 / sma20, np.nan)
        sqz_ratio_arr = np.where(atr20 > EPS, (2.0 * std20) / (1.5 * atr20), np.nan)

    bbw_pct_125 = _last_percentile_rank(bbw_20, 125, min_periods=30)
    squeeze_ratio = float(sqz_ratio_arr[-1]) if np.isfinite(sqz_ratio_arr[-1]) else float("nan")

    squeeze_bars = 0
    for k in range(n - 1, -1, -1):
        val = sqz_ratio_arr[k]
        if np.isfinite(val) and val <= 1.0:
            squeeze_bars += 1
        else:
            break

    # Intermediate EMA ribbon & EMA20 extension
    e8 = float(cs.ewm(span=8, adjust=False).mean().iloc[-1])
    e12 = float(cs.ewm(span=12, adjust=False).mean().iloc[-1])
    e16 = float(cs.ewm(span=16, adjust=False).mean().iloc[-1])
    e21 = float(cs.ewm(span=21, adjust=False).mean().iloc[-1])
    ema20_last = float(cs.ewm(span=20, adjust=False).mean().iloc[-1])

    if np.isfinite(atr20_last) and atr20_last > EPS:
        ribbon_spread_atr = (max(e8, e12, e16, e21) - min(e8, e12, e16, e21)) / atr20_last
        ema20_dist_atr = (c[-1] - ema20_last) / atr20_last
    else:
        ribbon_spread_atr = float("nan")
        ema20_dist_atr = float("nan")

    # Causal TrendLab OLS envelope convergence ratio
    tl_env_width_ratio, _ = _latest_trendlab_ols_env(df, h, l)

    # CHOP(14) at last bar
    if n >= 14:
        sum_tr14 = float(np.sum(tr[-14:]))
        hl14 = max(float(np.max(h[-14:]) - np.min(l[-14:])), EPS)
        chop14 = 100.0 * math.log10(max(sum_tr14 / hl14, 1.0)) / math.log10(14.0)
    else:
        chop14 = float("nan")

    # Volume dry-up 60-day percentile (5d SMA of volume ranked over 60d)
    v_sma5 = pd.Series(v).rolling(5, min_periods=3).mean().to_numpy(dtype=np.float64)
    vol_pct_60 = _last_percentile_rank(v_sma5, 60, min_periods=20)

    # Study 1B 7 features -> Frozen IS Ridge Score
    f_bbw = float(np.clip(1.0 - bbw_pct_125, 0.0, 1.0)) if np.isfinite(bbw_pct_125) else 0.0
    f_vpr = float(np.clip(1.0 - vpr_yz_252, 0.0, 1.0)) if np.isfinite(vpr_yz_252) else 0.0
    s_sqz_lvl = float(_ramp(squeeze_ratio, 0.60, 1.25, invert=True))
    if squeeze_bars <= 0:
        sqz_mat = 0.0
    elif squeeze_bars <= 20:
        sqz_mat = min(1.0, 0.45 + 0.0275 * float(squeeze_bars))
    elif squeeze_bars <= 35:
        sqz_mat = 1.0
    else:
        sqz_mat = 0.90
    f_sqz = max(0.65 * s_sqz_lvl + 0.35 * sqz_mat, s_sqz_lvl)

    s_env = float(_ramp(tl_env_width_ratio, 0.30, 0.95, invert=True))
    s_vov = float(_ramp(vov_10, 0.30, 0.85, invert=True))
    f_geom = 0.50 * s_env + 0.50 * s_vov
    f_vol = float(np.clip(1.0 - vol_pct_60, 0.0, 1.0)) if np.isfinite(vol_pct_60) else 0.0
    f_rib = float(_ramp(ribbon_spread_atr, 0.40, 2.00, invert=True))
    f_chop = float(_ramp(chop14, 48.0, 68.0, invert=False))

    x = np.array([f_bbw, f_vpr, f_sqz, f_geom, f_vol, f_rib, f_chop], dtype=np.float64)
    x = np.where(np.isfinite(x), x, 0.0)
    z = (x - FROZEN_MEANS) / FROZEN_STDS
    raw_ridge = float(np.dot(z, FROZEN_COEFS))
    r_scaled = float(np.clip((raw_ridge - FROZEN_Q01) / (FROZEN_Q99 - FROZEN_Q01), 0.0, 1.0) * 100.0)

    rng_atr = (bar_rng[-1] / atr14_last) if (np.isfinite(atr14_last) and atr14_last > EPS) else 9.9
    pre_bo_gate = bool(
        (not is_maru)
        and (rng_atr < 1.45)
        and np.isfinite(ema20_dist_atr)
        and (abs(ema20_dist_atr) <= 2.2)
    )

    score = r_scaled if pre_bo_gate else min(r_scaled, 15.0)
    if is_buyout_pin:
        score = 0.0

    # Orthogonal Accumulation / Institutional Absorption score (0-100)
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(bar_rng > EPS, (2.0 * c - h - l) / bar_rng, 0.0)
        close_pos = np.where(bar_rng > EPS, (c - l) / bar_rng, 0.5)
    v20 = v[-min(20, n) :]
    v20_sum = float(np.sum(v20))
    cmf_20 = float(np.sum(clv[-min(20, n) :] * v20)) / max(v20_sum, EPS) if v20_sum > EPS else 0.0
    ibs_5 = float(np.mean(close_pos[-min(5, n) :]))

    up_mask = c > c_prev
    dn_mask = c < c_prev
    up_v20 = float(np.sum(np.where(up_mask[-min(20, n) :], v20, 0.0)))
    dn_v20 = float(np.sum(np.where(dn_mask[-min(20, n) :], v20, 0.0)))
    if dn_v20 > EPS:
        udv_20 = up_v20 / dn_v20
    elif up_v20 > EPS:
        udv_20 = 2.0
    else:
        udv_20 = 1.0

    accum_score = 100.0 * (
        0.40 * float(_ramp(cmf_20, -0.15, 0.25))
        + 0.35 * float(_ramp(ibs_5, 0.35, 0.70))
        + 0.25 * float(_ramp(udv_20, 0.80, 1.80))
    )

    tier = classify_contraction_tier(score, is_buyout_pin)

    return {
        "contraction_score": round(float(score), 1),
        "contraction_tier": tier,
        "squeeze_bars": int(squeeze_bars),
        "squeeze_ratio": round(float(squeeze_ratio), 3) if np.isfinite(squeeze_ratio) else None,
        "bbw_pct_125": round(float(bbw_pct_125 * 100.0), 1) if np.isfinite(bbw_pct_125) else None,
        "vpr_252": round(float(vpr_yz_252 * 100.0), 1) if np.isfinite(vpr_yz_252) else None,
        "vol_pct_60": round(float(vol_pct_60 * 100.0), 1) if np.isfinite(vol_pct_60) else None,
        "ols_env_ratio": round(float(tl_env_width_ratio), 3) if np.isfinite(tl_env_width_ratio) else None,
        "accum_score": round(float(accum_score), 1) if np.isfinite(accum_score) else None,
        "is_buyout_pin": is_buyout_pin,
        "pre_bo_gate": pre_bo_gate,
    }


def compute_chart_overlays(
    df_in: Optional[pd.DataFrame],
    window: int = 250,
) -> Dict[str, List[Dict[str, Any]]]:
    """Compute strictly causal chart overlay series for LightweightCharts.

    Returns dict with keys:
    - `bb_upper`, `bb_lower`: 20-day Bollinger Bands +/- 2.0 sigma
    - `kc_upper`, `kc_lower`: 20-day Keltner Channels +/- 1.5 Wilder ATR(20)
    - `ols_upper`, `ols_lower`: trailing 35-bar causal TrendLab OLS upper/lower envelope
    """
    empty: Dict[str, List[Dict[str, Any]]] = {
        "bb_upper": [],
        "bb_lower": [],
        "kc_upper": [],
        "kc_lower": [],
        "ols_upper": [],
        "ols_lower": [],
    }
    if df_in is None or len(df_in) < 10:
        return empty

    win_len = len(df_in) if window <= 0 else int(window)
    # Include extra warmup bars before `win_len` so EMA/ATR/BB are settled at window start
    compute_bars = min(len(df_in), win_len + 120)
    df = _prepare_clean_ohlcv(df_in, max_bars=max(compute_bars, MAX_LOOKBACK_BARS))
    n = len(df)
    if n < 10:
        return empty

    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)

    c_prev = np.empty(n, dtype=np.float64)
    c_prev[0] = c[0]
    c_prev[1:] = c[:-1]
    bar_rng = np.maximum(h - l, 0.0)
    tr = np.maximum(bar_rng, np.maximum(np.abs(h - c_prev), np.abs(l - c_prev)))
    tr[0] = bar_rng[0]

    atr20 = _wilder_rma(tr, 20)
    cs = pd.Series(c)
    sma20 = cs.rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)
    std20 = cs.rolling(20, min_periods=10).std(ddof=0).to_numpy(dtype=np.float64)

    bb_up_arr = sma20 + 2.0 * std20
    bb_lo_arr = sma20 - 2.0 * std20
    kc_up_arr = sma20 + 1.5 * atr20
    kc_lo_arr = sma20 - 1.5 * atr20

    disp_start = max(0, n - win_len)
    dates = [idx.strftime("%Y-%m-%d") for idx in df.index]

    bb_upper: List[Dict[str, Any]] = []
    bb_lower: List[Dict[str, Any]] = []
    kc_upper: List[Dict[str, Any]] = []
    kc_lower: List[Dict[str, Any]] = []

    for i in range(disp_start, n):
        t_str = dates[i]
        if np.isfinite(bb_up_arr[i]) and np.isfinite(bb_lo_arr[i]) and bb_lo_arr[i] > 0:
            bb_upper.append({"time": t_str, "value": round(float(bb_up_arr[i]), 4)})
            bb_lower.append({"time": t_str, "value": round(float(bb_lo_arr[i]), 4)})
        if np.isfinite(kc_up_arr[i]) and np.isfinite(kc_lo_arr[i]) and kc_lo_arr[i] > 0:
            kc_upper.append({"time": t_str, "value": round(float(kc_up_arr[i]), 4)})
            kc_lower.append({"time": t_str, "value": round(float(kc_lo_arr[i]), 4)})

    ols_upper: List[Dict[str, Any]] = []
    ols_lower: List[Dict[str, Any]] = []
    _, ols_params = _latest_trendlab_ols_env(df, h, l)
    if ols_params is not None:
        hs, hi_b, ls, li_b, t0_idx = ols_params
        line_start = max(disp_start, min(t0_idx, n - 1))
        for i in range(line_start, n):
            u_val = hs * float(i) + hi_b
            l_val = ls * float(i) + li_b
            if np.isfinite(u_val) and np.isfinite(l_val) and u_val > 0 and l_val > 0 and u_val >= l_val:
                ols_upper.append({"time": dates[i], "value": round(float(u_val), 4)})
                ols_lower.append({"time": dates[i], "value": round(float(l_val), 4)})
        if len(ols_upper) < 2 or len(ols_lower) < 2:
            ols_upper, ols_lower = [], []

    return {
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "kc_upper": kc_upper,
        "kc_lower": kc_lower,
        "ols_upper": ols_upper,
        "ols_lower": ols_lower,
    }


# ---------------------------------------------------------------------------
# Universe Snapshot Builder & Safe DataFrame Enrichment
# ---------------------------------------------------------------------------

def _get_latest_spy_date() -> str:
    try:
        spy = datastore.load_bars("SPY")
        if spy is not None and not spy.empty:
            return pd.to_datetime(spy.index[-1]).strftime("%Y-%m-%d")
    except Exception:
        pass
    return ""


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{uuid.uuid4().hex[:8]}.tmp{path.suffix}")
    try:
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def build_contraction_snapshot(
    symbols: Optional[Iterable[str]] = None,
    force_refresh: bool = False,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Compute or load cached latest-bar contraction snapshot across active symbols."""
    latest_date = _get_latest_spy_date()
    req_syms = [str(s).strip().upper() for s in symbols if s] if symbols is not None else None

    if not force_refresh and SNAPSHOT_PATH.exists():
        try:
            cached = pd.read_parquet(SNAPSHOT_PATH)
            has_cols = all(col in cached.columns for col in ["symbol", "as_of_date"] + CONTRACTION_COLS)
            if not cached.empty and has_cols:
                cached_dt = str(cached["as_of_date"].iloc[0])[:10]
                if not latest_date or cached_dt == latest_date:
                    if req_syms is None:
                        return cached
                    cached_set = set(cached["symbol"].astype(str))
                    if len(req_syms) == 0 or (sum(1 for s in req_syms if s in cached_set) / len(req_syms)) >= 0.95:
                        return cached
        except Exception:
            pass

    if req_syms is not None:
        target_syms = sorted(set(req_syms))
    else:
        target_syms = [
            s for s in datastore.list_symbols()
            if not s.endswith("=F") and not s.startswith("^") and "." not in s
        ]

    as_of = latest_date or pd.Timestamp.now().strftime("%Y-%m-%d")

    def _worker(sym: str) -> Optional[Dict[str, Any]]:
        try:
            df_bars = datastore.load_bars(sym)
            if df_bars is None or len(df_bars) < 30:
                return None
            metrics = compute_latest_contraction(df_bars)
            row: Dict[str, Any] = {"symbol": sym, "as_of_date": as_of}
            for col in CONTRACTION_COLS:
                row[col] = metrics.get(col)
            return row
        except Exception:
            return None

    rows: List[Dict[str, Any]] = []
    if target_syms:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for r in executor.map(_worker, target_syms):
                if r is not None:
                    rows.append(r)

    if not rows:
        return pd.DataFrame(columns=["symbol", "as_of_date"] + CONTRACTION_COLS)

    snap_df = pd.DataFrame(rows)
    if req_syms is None or len(rows) >= 200:
        _atomic_write_parquet(snap_df, SNAPSHOT_PATH)
    return snap_df


def enrich_dataframe_with_contraction(
    df: pd.DataFrame,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Left-join latest contraction metrics onto a symbol-keyed DataFrame without altering order."""
    if df is None or df.empty or "symbol" not in df.columns:
        return df

    syms = df["symbol"].dropna().astype(str).str.upper().unique().tolist()
    snap = build_contraction_snapshot(symbols=syms, force_refresh=force_refresh)
    out = df.copy()

    drop_cols = [c for c in CONTRACTION_COLS if c in out.columns]
    if drop_cols:
        out = out.drop(columns=drop_cols)

    if snap.empty:
        for col in CONTRACTION_COLS:
            if col == "contraction_tier":
                out[col] = "Loose"
            elif col == "squeeze_bars":
                out[col] = 0
            elif col == "is_buyout_pin":
                out[col] = False
            else:
                out[col] = np.nan
        return out

    snap_sub = snap[["symbol"] + CONTRACTION_COLS].drop_duplicates(subset=["symbol"])
    orig_index = out.index
    out = out.merge(snap_sub, on="symbol", how="left")
    out.index = orig_index
    out["contraction_tier"] = out["contraction_tier"].fillna("Loose")
    out["squeeze_bars"] = out["squeeze_bars"].fillna(0).astype(int)
    out["is_buyout_pin"] = out["is_buyout_pin"].fillna(False).astype(bool)
    return out
