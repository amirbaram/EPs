"""undercut_detectors — Causal undercut detectors built on `swing_pivots.py`.

First detector: Daily Pivot Low First-Undercut Detector
-------------------------------------------------------
Using `swing_pivots.SwingPivots(tf="1D")`, tracks the most recent confirmed
pivot low `P` (confirmed prior to the current bar) and detects the FIRST bar
`i` whose low satisfies:

    low[i] <= P - threshold_atr * ATR14[i]
    (equivalently, depth_atr = (P - low[i]) / ATR14[i] >= threshold_atr)

Threshold semantics (`threshold_atr`, an ATR fraction):
  - > 0 : bar's low breaches strictly below `P` by at least `threshold_atr * ATR`
  - = 0 : bar's low touches or breaches `P` (`low[i] <= P`)
  - < 0 : bar's low reaches close to `P` from above (within `|threshold_atr| * ATR`)

Once a confirmed pivot low has been undercut (at `threshold_atr`), no further
undercuts are emitted until a NEW confirmed pivot low is formed, resetting the
state machine so only the first undercut per confirmed pivot low is detected.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

import datastore
import swing_pivots as sp
import trendlab

UNDERCUT_LOW_COLS = [
    "uc_has_pivot_low",
    "uc_pivot_low_price",
    "uc_pivot_low_date",
    "uc_pivot_low_conf_date",
    "uc_pivot_low_tag",
    "uc_pivot_low_bar_age",
    "uc_atr14",
    "uc_cur_depth_atr",
    "uc_prev_max_depth_atr",
]


def _empty_latest_state() -> dict[str, Any]:
    return {
        "uc_has_pivot_low": False,
        "uc_pivot_low_price": None,
        "uc_pivot_low_date": None,
        "uc_pivot_low_conf_date": None,
        "uc_pivot_low_tag": None,
        "uc_pivot_low_bar_age": None,
        "uc_atr14": None,
        "uc_cur_depth_atr": None,
        "uc_prev_max_depth_atr": None,
    }


@dataclass(frozen=True)
class PivotLowUndercutEvent:
    bar: int
    date: str
    low: float
    close: float
    pivot_low_bar: int
    pivot_low_date: str
    pivot_low_conf_bar: int
    pivot_low_conf_date: str
    pivot_low_price: float
    pivot_low_tag: str
    atr: float
    threshold_atr: float
    trigger_price: float
    depth_atr: float


@dataclass
class PivotLowUndercutResult:
    events: list[PivotLowUndercutEvent]
    is_undercut_bar: np.ndarray
    is_current_undercut: bool
    current_event: PivotLowUndercutEvent | None
    latest_state: dict[str, Any]
    swing_pivots_result: sp.SwingPivotsResult


def is_first_undercut_at_threshold(
    cur_depth_atr: float | None,
    prev_max_depth_atr: float | None,
    threshold_atr: float = 0.0,
    has_pivot_low: bool = True,
) -> bool:
    """Evaluate threshold-independent state for a specific `threshold_atr`."""
    if not has_pivot_low or cur_depth_atr is None:
        return False
    cur_val = float(cur_depth_atr)
    if math.isnan(cur_val):
        return False
    thr = float(threshold_atr)
    if prev_max_depth_atr is not None:
        prev_val = float(prev_max_depth_atr)
        if not math.isnan(prev_val) and prev_val >= thr:
            return False
    return cur_val >= thr


def filter_first_undercut_mask(
    df: pd.DataFrame,
    threshold_atr: float = 0.0,
) -> pd.Series:
    """Vectorized filter mask on a snapshot DataFrame for any `threshold_atr`."""
    if df is None or df.empty:
        return pd.Series(False, index=df.index if df is not None else None, dtype=bool)
    required = ("uc_has_pivot_low", "uc_cur_depth_atr", "uc_prev_max_depth_atr")
    if any(col not in df.columns for col in required):
        return pd.Series(False, index=df.index, dtype=bool)

    thr = float(threshold_atr)
    has_piv = df["uc_has_pivot_low"].fillna(False).astype(bool)
    cur_d = pd.to_numeric(df["uc_cur_depth_atr"], errors="coerce")
    prev_d = pd.to_numeric(df["uc_prev_max_depth_atr"], errors="coerce")
    return has_piv & cur_d.notna() & (cur_d >= thr) & (prev_d.isna() | (prev_d < thr))


def _compute_latest_state_from_result(
    work: pd.DataFrame,
    sp_res: sp.SwingPivotsResult,
) -> dict[str, Any]:
    n = len(work)
    if n == 0:
        return _empty_latest_state()

    last_bar = n - 1
    atr_arr = sp_res.atr
    last_atr = float(atr_arr[last_bar])
    if math.isnan(last_atr) or last_atr <= 0.0:
        return _empty_latest_state()

    # Most recent confirmed pivot low whose confirmation occurred strictly before `last_bar`
    active_low: sp.ConfirmedPivot | None = None
    for p in reversed(sp_res.confirmed_pivots):
        if (not p.is_high) and p.conf_bar < last_bar:
            active_low = p
            break
    if active_low is None:
        return _empty_latest_state()

    lows = work["low"].to_numpy(dtype=np.float64)
    last_low = float(lows[last_bar])
    if math.isnan(last_low):
        return _empty_latest_state()

    p_price = float(active_low.price)
    cur_depth = (p_price - last_low) / last_atr

    prev_max_depth: float | None = None
    for j in range(active_low.conf_bar + 1, last_bar):
        a_j = float(atr_arr[j])
        l_j = float(lows[j])
        if math.isnan(a_j) or a_j <= 0.0 or math.isnan(l_j):
            continue
        d_j = (p_price - l_j) / a_j
        if prev_max_depth is None or d_j > prev_max_depth:
            prev_max_depth = d_j

    return {
        "uc_has_pivot_low": True,
        "uc_pivot_low_price": p_price,
        "uc_pivot_low_date": str(work.index[active_low.bar])[:10],
        "uc_pivot_low_conf_date": str(work.index[active_low.conf_bar])[:10],
        "uc_pivot_low_tag": active_low.tag,
        "uc_pivot_low_bar_age": int(last_bar - active_low.bar),
        "uc_atr14": last_atr,
        "uc_cur_depth_atr": float(cur_depth),
        "uc_prev_max_depth_atr": prev_max_depth,
    }


def detect_pivot_low_undercuts(
    df: pd.DataFrame,
    threshold_atr: float = 0.0,
    theta: float | None = None,
    tf: str = "1D",
    atr_length: int = 14,
    eq_tol_atr: float = 0.1,
    struct_confirm: bool = True,
    intrabar: bool = True,
    lookback_bars: int | None = None,
) -> PivotLowUndercutResult:
    """Detect first undercuts of each recent confirmed SwingPivots low over `df`."""
    if df is None or len(df) == 0:
        empty_sp = sp.detect_swing_pivots(pd.DataFrame(), theta=theta, tf=tf, atr_length=atr_length)
        return PivotLowUndercutResult(
            events=[],
            is_undercut_bar=np.zeros(0, dtype=bool),
            is_current_undercut=False,
            current_event=None,
            latest_state=_empty_latest_state(),
            swing_pivots_result=empty_sp,
        )

    work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
    sp_res = sp.detect_swing_pivots(
        work,
        theta=theta,
        tf=tf,
        atr_length=atr_length,
        eq_tol_atr=eq_tol_atr,
        struct_confirm=struct_confirm,
        intrabar=intrabar,
    )

    n = len(work)
    lows = work["low"].to_numpy(dtype=np.float64)
    closes = work["close"].to_numpy(dtype=np.float64)
    atr_arr = sp_res.atr
    dates = [str(idx)[:10] for idx in work.index]
    thr = float(threshold_atr)

    events: list[PivotLowUndercutEvent] = []
    is_undercut_bar = np.zeros(n, dtype=bool)

    active_low: sp.ConfirmedPivot | None = None
    active_low_undercut = False

    for i in range(n):
        atr_i = float(atr_arr[i])
        low_i = float(lows[i])
        if (
            active_low is not None
            and not active_low_undercut
            and not math.isnan(atr_i)
            and atr_i > 0.0
            and not math.isnan(low_i)
        ):
            p_price = float(active_low.price)
            depth = (p_price - low_i) / atr_i
            if depth >= thr:
                is_undercut_bar[i] = True
                active_low_undercut = True
                events.append(
                    PivotLowUndercutEvent(
                        bar=i,
                        date=dates[i],
                        low=low_i,
                        close=float(closes[i]),
                        pivot_low_bar=active_low.bar,
                        pivot_low_date=dates[active_low.bar],
                        pivot_low_conf_bar=active_low.conf_bar,
                        pivot_low_conf_date=dates[active_low.conf_bar],
                        pivot_low_price=p_price,
                        pivot_low_tag=active_low.tag,
                        atr=atr_i,
                        threshold_atr=thr,
                        trigger_price=p_price - thr * atr_i,
                        depth_atr=float(depth),
                    )
                )

        # Update active confirmed pivot low at the end of bar i so a pivot low
        # never undercuts itself and U&R outside bars still evaluate against the prior low.
        if sp_res.pivot_confirmed[i] == -1:
            piv_idx = int(sp_res.confirmed_pivot_idx[i])
            if piv_idx >= 0:
                active_low = sp_res.confirmed_pivots[piv_idx]
                active_low_undercut = False

    is_current = bool(n > 0 and is_undercut_bar[-1])
    current_event = events[-1] if is_current else None
    latest_state = _compute_latest_state_from_result(work, sp_res)

    return PivotLowUndercutResult(
        events=events,
        is_undercut_bar=is_undercut_bar,
        is_current_undercut=is_current,
        current_event=current_event,
        latest_state=latest_state,
        swing_pivots_result=sp_res,
    )


def compute_latest_state_from_pivots(
    df: pd.DataFrame,
    sp_res: sp.SwingPivotsResult,
) -> dict[str, Any]:
    """Compute latest pivot-low undercut state reusing an already-computed SwingPivotsResult."""
    return _compute_latest_state_from_result(df, sp_res)


def compute_latest_state_from_trendlab(
    df: pd.DataFrame,
    tl_res: dict[str, Any] | None = None,
    atr_fraction: float | None = None,
    lookback_bars: int | None = 360,
) -> dict[str, Any]:
    """Compute latest pivot-low undercut state using `trendlab` confirmed pivots."""
    if df is None or df.empty:
        return _empty_latest_state()

    if tl_res is None:
        if len(df) < trendlab.ATR_LEN + 2:
            return _empty_latest_state()
        work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
        tl_res = trendlab._compute(work, atr_fraction=atr_fraction)
    else:
        work = df

    n = len(work)
    if n == 0:
        return _empty_latest_state()
    last_bar = n - 1
    atr_arr = trendlab.atr_series(work)
    last_atr = float(atr_arr[last_bar])
    if math.isnan(last_atr) or last_atr <= 0.0:
        return _empty_latest_state()

    pidx = tl_res["pidx"]
    pprice = tl_res["pprice"]
    ptype = tl_res["ptype"]
    ptag = tl_res["ptag"]
    pconf = tl_res["pconf"]

    active_k: int | None = None
    for k in range(len(pidx) - 1, -1, -1):
        if int(ptype[k]) == trendlab.PIVOT_LOW and int(pconf[k]) < last_bar:
            active_k = k
            break
    if active_k is None:
        return _empty_latest_state()

    p_price = float(pprice[active_k])
    p_bar = int(pidx[active_k])
    p_conf = int(pconf[active_k])
    p_tag = str(ptag[active_k])

    lows = work["low"].to_numpy(dtype=np.float64)
    last_low = float(lows[last_bar])
    if math.isnan(last_low):
        return _empty_latest_state()

    cur_depth = (p_price - last_low) / last_atr
    prev_max_depth: float | None = None
    for j in range(p_conf + 1, last_bar):
        a_j = float(atr_arr[j])
        l_j = float(lows[j])
        if math.isnan(a_j) or a_j <= 0.0 or math.isnan(l_j):
            continue
        d_j = (p_price - l_j) / a_j
        if prev_max_depth is None or d_j > prev_max_depth:
            prev_max_depth = d_j

    return {
        "uc_has_pivot_low": True,
        "uc_pivot_low_price": p_price,
        "uc_pivot_low_date": str(work.index[p_bar])[:10],
        "uc_pivot_low_conf_date": str(work.index[p_conf])[:10],
        "uc_pivot_low_tag": p_tag,
        "uc_pivot_low_bar_age": int(last_bar - p_bar),
        "uc_atr14": last_atr,
        "uc_cur_depth_atr": float(cur_depth),
        "uc_prev_max_depth_atr": prev_max_depth,
    }


def compute_latest_pivot_low_undercut_state(
    df: pd.DataFrame,
    theta: float | None = None,
    tf: str = "1D",
    atr_length: int = 14,
    eq_tol_atr: float = 0.1,
    struct_confirm: bool = True,
    intrabar: bool = True,
    lookback_bars: int | None = 400,
) -> dict[str, Any]:
    """Compute threshold-independent pivot-low undercut state for the latest bar of `df`."""
    if df is None or len(df) < atr_length + 2:
        return _empty_latest_state()

    work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
    sp_res = sp.detect_swing_pivots(
        work,
        theta=theta,
        tf=tf,
        atr_length=atr_length,
        eq_tol_atr=eq_tol_atr,
        struct_confirm=struct_confirm,
        intrabar=intrabar,
    )
    return _compute_latest_state_from_result(work, sp_res)


def enrich_dataframe_with_pivot_low_undercut(
    df: pd.DataFrame,
    max_workers: int = 8,
    lookback_bars: int | None = 400,
) -> pd.DataFrame:
    """Left-join latest pivot-low undercut state onto a symbol-keyed DataFrame."""
    if df is None or df.empty or "symbol" not in df.columns:
        return df

    syms = df["symbol"].dropna().astype(str).str.upper().unique().tolist()
    out = df.copy()
    for col in UNDERCUT_LOW_COLS:
        if col in out.columns:
            out = out.drop(columns=[col])

    def _worker(sym: str) -> dict[str, Any]:
        try:
            bars = datastore.load_bars(sym)
            st = compute_latest_pivot_low_undercut_state(bars, lookback_bars=lookback_bars)
        except Exception:
            st = _empty_latest_state()
        return {"symbol": sym, **st}

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for item in executor.map(_worker, syms):
            rows.append(item)

    if not rows:
        for col in UNDERCUT_LOW_COLS:
            out[col] = False if col == "uc_has_pivot_low" else np.nan
        return out

    snap = pd.DataFrame(rows).drop_duplicates(subset=["symbol"])
    orig_index = out.index
    out["_uc_sym_key"] = out["symbol"].astype(str).str.upper()
    snap = snap.rename(columns={"symbol": "_uc_sym_key"})
    out = out.merge(snap[["_uc_sym_key"] + UNDERCUT_LOW_COLS], on="_uc_sym_key", how="left")
    out = out.drop(columns=["_uc_sym_key"])
    out.index = orig_index
    out["uc_has_pivot_low"] = out["uc_has_pivot_low"].fillna(False).astype(bool)
    return out


# ── Moving Average First-Undercut Detector (`undercut_ma`) ───────────────────
MA_UNDERCUT_NAMES = ("ema10", "ema20", "sma50")
MA_UNDERCUT_LABELS = {"ema10": "10 EMA", "ema20": "20 EMA", "sma50": "50 SMA"}
MA_UNDERCUT_SHORT = {"ema10": "10E", "ema20": "20E", "sma50": "50S"}
MA_UNDERCUT_DEFAULT_MIN_BARS_ABOVE = 5


@dataclass(frozen=True)
class MAUndercutEvent:
    bar: int
    date: str
    ma_name: str
    ma_price: float
    low: float
    close: float
    atr: float
    threshold_atr: float
    trigger_price: float
    depth_atr: float
    consec_above: int


@dataclass
class MAUndercutResult:
    events_by_ma: dict[str, list[MAUndercutEvent]]
    is_undercut_bar_by_ma: dict[str, np.ndarray]
    is_current_undercut_by_ma: dict[str, bool]
    is_current_undercut: bool
    triggered_mas: list[str]
    latest_state: dict[str, Any]


def _empty_ma_detail() -> dict[str, Any]:
    return {
        "eligible": False,
        "consec_above": 0,
        "ma_price": None,
        "cur_depth_atr": None,
        "streak_depths": [],
        "reclaimed": False,
    }


def _empty_latest_ma_state(min_bars_above: int = MA_UNDERCUT_DEFAULT_MIN_BARS_ABOVE) -> dict[str, Any]:
    return {
        "uc_ma_atr14": None,
        "uc_ma_min_bars_above": int(min_bars_above),
        "uc_ma_any_eligible": False,
        "uc_ma_details": {m: _empty_ma_detail() for m in MA_UNDERCUT_NAMES},
    }


def _compute_ma_arrays(
    df: pd.DataFrame,
    atr_length: int = 14,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Compute 10 EMA, 20 EMA, 50 SMA, and Wilder ATR arrays for `df`."""
    closes_s = pd.to_numeric(df["close"], errors="coerce").astype(np.float64)
    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = closes_s.to_numpy(dtype=np.float64)
    atr = sp.atr_wilder(highs, lows, closes, length=atr_length)
    ma_map = {
        "ema10": closes_s.ewm(span=10, adjust=False).mean().to_numpy(dtype=np.float64),
        "ema20": closes_s.ewm(span=20, adjust=False).mean().to_numpy(dtype=np.float64),
        "sma50": closes_s.rolling(50, min_periods=50).mean().to_numpy(dtype=np.float64),
    }
    return ma_map, atr


def _compute_latest_ma_state_from_arrays(
    work: pd.DataFrame,
    ma_map: dict[str, np.ndarray],
    atr: np.ndarray,
    min_bars_above: int = MA_UNDERCUT_DEFAULT_MIN_BARS_ABOVE,
    mas: tuple[str, ...] = MA_UNDERCUT_NAMES,
) -> dict[str, Any]:
    n = len(work)
    if n == 0:
        return _empty_latest_ma_state(min_bars_above=min_bars_above)

    last = n - 1
    last_atr = float(atr[last])
    if math.isnan(last_atr) or last_atr <= 0.0:
        return _empty_latest_ma_state(min_bars_above=min_bars_above)

    lows = pd.to_numeric(work["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=np.float64)
    last_low = float(lows[last])
    last_close = float(closes[last])
    if math.isnan(last_low) or math.isnan(last_close):
        return _empty_latest_ma_state(min_bars_above=min_bars_above)

    details: dict[str, dict[str, Any]] = {}
    any_eligible = False

    for m_name in mas:
        ma_arr = ma_map.get(m_name)
        if ma_arr is None or len(ma_arr) != n:
            details[m_name] = _empty_ma_detail()
            continue

        last_ma = float(ma_arr[last])
        if math.isnan(last_ma) or last_ma <= 0.0:
            details[m_name] = _empty_ma_detail()
            continue

        consec_above = 0
        k = last - 1
        while k >= 0:
            m_k = float(ma_arr[k])
            a_k = float(atr[k])
            l_k = float(lows[k])
            c_k = float(closes[k])
            if (
                math.isnan(m_k)
                or math.isnan(a_k)
                or a_k <= 0.0
                or math.isnan(l_k)
                or math.isnan(c_k)
                or c_k <= m_k
            ):
                break
            consec_above += 1
            k -= 1

        eligible = consec_above >= int(min_bars_above)
        cur_depth = (last_ma - last_low) / last_atr
        streak_depths: list[float] = []
        if eligible:
            any_eligible = True
            streak_start = last - consec_above
            for j in range(streak_start + int(min_bars_above), last):
                d_j = (float(ma_arr[j]) - float(lows[j])) / float(atr[j])
                streak_depths.append(float(d_j))

        details[m_name] = {
            "eligible": bool(eligible),
            "consec_above": int(consec_above),
            "ma_price": float(last_ma),
            "cur_depth_atr": float(cur_depth),
            "streak_depths": streak_depths,
            "reclaimed": bool(last_close > last_ma),
        }

    return {
        "uc_ma_atr14": float(last_atr),
        "uc_ma_min_bars_above": int(min_bars_above),
        "uc_ma_any_eligible": bool(any_eligible),
        "uc_ma_details": details,
    }


def compute_latest_ma_undercut_state(
    df: pd.DataFrame,
    min_bars_above: int = MA_UNDERCUT_DEFAULT_MIN_BARS_ABOVE,
    atr_length: int = 14,
    mas: tuple[str, ...] = MA_UNDERCUT_NAMES,
    lookback_bars: int | None = 260,
) -> dict[str, Any]:
    """Compute threshold-independent 10 EMA / 20 EMA / 50 SMA undercut state for latest bar."""
    if df is None or len(df) < max(atr_length + 2, int(min_bars_above) + 1):
        return _empty_latest_ma_state(min_bars_above=min_bars_above)

    work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
    ma_map, atr = _compute_ma_arrays(work, atr_length=atr_length)
    return _compute_latest_ma_state_from_arrays(
        work,
        ma_map,
        atr,
        min_bars_above=min_bars_above,
        mas=mas,
    )


def detect_ma_undercuts(
    df: pd.DataFrame,
    threshold_atr: float = 0.0,
    min_bars_above: int = MA_UNDERCUT_DEFAULT_MIN_BARS_ABOVE,
    atr_length: int = 14,
    mas: tuple[str, ...] = MA_UNDERCUT_NAMES,
    lookback_bars: int | None = None,
) -> MAUndercutResult:
    """Detect causal MA undercuts across 10 EMA / 20 EMA / 50 SMA after >=5 closes above."""
    if df is None or len(df) == 0:
        return MAUndercutResult(
            events_by_ma={m: [] for m in mas},
            is_undercut_bar_by_ma={m: np.zeros(0, dtype=bool) for m in mas},
            is_current_undercut_by_ma={m: False for m in mas},
            is_current_undercut=False,
            triggered_mas=[],
            latest_state=_empty_latest_ma_state(min_bars_above=min_bars_above),
        )

    work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
    n = len(work)
    ma_map, atr = _compute_ma_arrays(work, atr_length=atr_length)
    lows = pd.to_numeric(work["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(work["close"], errors="coerce").to_numpy(dtype=np.float64)
    dates = [str(idx)[:10] for idx in work.index]
    thr = float(threshold_atr)
    min_req = int(min_bars_above)

    events_by_ma: dict[str, list[MAUndercutEvent]] = {}
    is_uc_by_ma: dict[str, np.ndarray] = {}
    is_cur_by_ma: dict[str, bool] = {}
    triggered_mas: list[str] = []

    for m_name in mas:
        ma_arr = ma_map.get(m_name)
        events: list[MAUndercutEvent] = []
        uc_bars = np.zeros(n, dtype=bool)
        if ma_arr is not None and len(ma_arr) == n:
            consec_above = 0
            waiting_reclaim = False
            for i in range(n):
                m_i = float(ma_arr[i])
                a_i = float(atr[i])
                l_i = float(lows[i])
                c_i = float(closes[i])
                if (
                    math.isnan(m_i)
                    or m_i <= 0.0
                    or math.isnan(a_i)
                    or a_i <= 0.0
                    or math.isnan(l_i)
                    or math.isnan(c_i)
                ):
                    consec_above = 0
                    waiting_reclaim = False
                    continue

                triggered = False
                if (not waiting_reclaim) and consec_above >= min_req:
                    depth = (m_i - l_i) / a_i
                    if depth >= thr:
                        triggered = True
                        waiting_reclaim = True
                        uc_bars[i] = True
                        events.append(
                            MAUndercutEvent(
                                bar=i,
                                date=dates[i],
                                ma_name=m_name,
                                ma_price=float(m_i),
                                low=float(l_i),
                                close=float(c_i),
                                atr=float(a_i),
                                threshold_atr=thr,
                                trigger_price=float(m_i - thr * a_i),
                                depth_atr=float(depth),
                                consec_above=int(consec_above),
                            )
                        )

                if c_i > m_i:
                    consec_above += 1
                    if not triggered:
                        waiting_reclaim = False
                else:
                    consec_above = 0

        events_by_ma[m_name] = events
        is_uc_by_ma[m_name] = uc_bars
        cur_hit = bool(n > 0 and uc_bars[-1])
        is_cur_by_ma[m_name] = cur_hit
        if cur_hit:
            triggered_mas.append(m_name)

    latest_state = _compute_latest_ma_state_from_arrays(
        work,
        ma_map,
        atr,
        min_bars_above=min_req,
        mas=mas,
    )
    return MAUndercutResult(
        events_by_ma=events_by_ma,
        is_undercut_bar_by_ma=is_uc_by_ma,
        is_current_undercut_by_ma=is_cur_by_ma,
        is_current_undercut=bool(triggered_mas),
        triggered_mas=triggered_mas,
        latest_state=latest_state,
    )


def is_ma_undercut_at_threshold(
    detail: dict[str, Any] | None,
    threshold_atr: float = 0.0,
) -> bool:
    """Replay threshold trigger on a precomputed MA streak state without re-scanning bars."""
    if not detail or not detail.get("eligible") or detail.get("cur_depth_atr") is None:
        return False

    cur_d = float(detail["cur_depth_atr"])
    if math.isnan(cur_d):
        return False

    thr = float(threshold_atr)
    waiting = False
    for d_j in detail.get("streak_depths") or []:
        if d_j is None:
            waiting = False
            continue
        dv = float(d_j)
        if (not waiting) and (not math.isnan(dv)) and dv >= thr:
            waiting = True
        else:
            waiting = False
    return (not waiting) and (cur_d >= thr)


def evaluate_ma_undercut_state(
    ma_state: dict[str, Any] | None,
    threshold_atr: float = 0.0,
    ma_filter: str = "all",
) -> dict[str, Any]:
    """Evaluate cached `uc_ma_state` for a threshold and optional single-MA filter."""
    empty_out = {
        "uc_ma_triggered": False,
        "uc_ma_list": [],
        "uc_ma_labels": [],
        "uc_ma_short_labels": [],
        "uc_ma_primary": None,
        "uc_ma_primary_label": None,
        "uc_ma_primary_price": None,
        "uc_ma_max_depth_atr": None,
        "uc_ma_reclaimed": False,
        "uc_ma_consec_above": 0,
    }
    if not ma_state or not ma_state.get("uc_ma_any_eligible"):
        return empty_out

    details = ma_state.get("uc_ma_details") or {}
    ma_candidates = [ma_filter] if ma_filter in MA_UNDERCUT_NAMES else list(MA_UNDERCUT_NAMES)
    triggered_mas = [
        m for m in ma_candidates if is_ma_undercut_at_threshold(details.get(m), threshold_atr=threshold_atr)
    ]
    if not triggered_mas:
        return empty_out

    # Priority for primary MA: sma50 > ema20 > ema10
    priority = ("sma50", "ema20", "ema10")
    primary = next((m for m in priority if m in triggered_mas), triggered_mas[-1])
    p_detail = details[primary]
    max_depth = max(float(details[m]["cur_depth_atr"]) for m in triggered_mas)

    return {
        "uc_ma_triggered": True,
        "uc_ma_list": triggered_mas,
        "uc_ma_labels": [MA_UNDERCUT_LABELS[m] for m in triggered_mas],
        "uc_ma_short_labels": [MA_UNDERCUT_SHORT[m] for m in triggered_mas],
        "uc_ma_primary": primary,
        "uc_ma_primary_label": MA_UNDERCUT_LABELS[primary],
        "uc_ma_primary_price": p_detail.get("ma_price"),
        "uc_ma_max_depth_atr": float(max_depth),
        "uc_ma_reclaimed": bool(p_detail.get("reclaimed", False)),
        "uc_ma_consec_above": int(p_detail.get("consec_above", 0)),
    }
