"""drendel_gaps — Causal Drendel Gap Indicator and Support Gap Undercut detector.

Implements the 3-state Drendel Gap Indicator rules cleanly without lookahead:
  1. Untested / Unfilled Gap ("untested")
  2. Support Gap ("support") — Gap Up entered intraday (low <= top) with close > bottom
  3. Resistance Gap ("resistance") — Gap Down entered intraday (high >= bottom) with close < top

Rules (strictly causal bar-by-bar):
  - Rule A (Creation):
      * Gap Up:   Day 2 Low  > Day 1 Close -> [bottom = Day 1 Close, top = Day 2 Low]
      * Gap Down: Day 2 High < Day 1 Close -> [bottom = Day 2 High, top = Day 1 Close]
  - Rule B (Transition):
      * Untested Gap Up   -> Support Gap    when low[i]  <= top    and close[i] > bottom
      * Untested Gap Down -> Resistance Gap when high[i] >= bottom and close[i] < top
  - Rule C (Close-Only Shrinking):
      * Gap Up:   if close[i] < top    (still > bottom), top = close[i]
      * Gap Down: if close[i] > bottom (still < top),    bottom = close[i]
      Intraday wicks into the gap never shrink the box boundary.
  - Rule D (Deletion):
      * Gap Up deleted when close[i] <= bottom (Day 1 Close)
      * Gap Down deleted when close[i] >= top (Day 1 Close)

Support Gap Undercut:
  Detects when the current candle's low enters/touches (or approaches, for negative
  ATR threshold) an active Support Gap from above (requiring a prior close strictly
  above the gap's top before arming/re-arming after each trigger).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

import swing_pivots as sp


@dataclass
class DrendelGap:
    gap_id: int
    direction: str  # "up" | "down"
    state: str  # "untested" | "support" | "resistance"
    day1_bar: int
    day1_date: str
    day2_bar: int
    day2_date: str
    day1_close: float
    orig_top: float
    orig_bottom: float
    top: float
    bottom: float
    tested_bar: int | None
    tested_date: str | None
    touch_count: int
    shrunk: bool
    active: bool
    deleted_bar: int | None
    deleted_date: str | None
    gap_pct: float


@dataclass
class DrendelGapsResult:
    n: int
    all_gaps: list[DrendelGap]
    active_gaps: list[DrendelGap]
    active_support: list[DrendelGap]
    active_resistance: list[DrendelGap]
    active_untested: list[DrendelGap]


@dataclass(frozen=True)
class GapUndercutEvent:
    bar: int
    date: str
    gap_id: int
    prev_gap_state: str  # "support" | "untested"
    day2_date: str
    tested_date: str | None
    gap_bottom: float
    gap_top_entering: float
    gap_orig_top: float
    gap_pct: float
    low: float
    close: float
    atr: float
    threshold_atr: float
    depth_atr: float
    close_posture: str  # "reclaim" | "inside" | "broken"


@dataclass
class GapUndercutResult:
    gaps_result: DrendelGapsResult
    events: list[GapUndercutEvent]
    is_undercut_bar: np.ndarray
    is_current_undercut: bool
    current_events: list[GapUndercutEvent]
    latest_state: dict[str, Any]


def _empty_gap_state() -> dict[str, Any]:
    return {
        "uc_gap_atr14": None,
        "uc_gap_any_eligible": False,
        "uc_gap_candidates": [],
        "active_support_count": 0,
        "active_untested_count": 0,
        "active_resistance_count": 0,
        "active_gaps": [],
    }


def _close_posture_up(close_i: float, entering_top: float, entering_bottom: float) -> str:
    if close_i > entering_top:
        return "reclaim"
    if close_i > entering_bottom:
        return "inside"
    return "broken"


def _step_drendel_gaps(
    df: pd.DataFrame,
    threshold_atr: float = 0.0,
    include_untested: bool = False,
    atr_length: int = 14,
    collect_events: bool = True,
) -> tuple[
    DrendelGapsResult,
    list[GapUndercutEvent],
    np.ndarray,
    dict[str, Any],
]:
    if df is None or len(df) == 0:
        empty_gr = DrendelGapsResult(n=0, all_gaps=[], active_gaps=[], active_support=[], active_resistance=[], active_untested=[])
        return empty_gr, [], np.zeros(0, dtype=bool), _empty_gap_state()

    n = len(df)
    last = n - 1
    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=np.float64)
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=np.float64)
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=np.float64)
    atr = sp.atr_wilder(highs, lows, closes, length=atr_length)
    dates = [str(idx)[:10] for idx in df.index]

    thr = float(threshold_atr)
    all_gaps: list[DrendelGap] = []
    active_list: list[DrendelGap] = []
    # Per active gap id -> tracking dicts for support & untested arming + depth history
    sup_armed: dict[int, bool] = {}
    unt_armed: dict[int, bool] = {}
    sup_streak: dict[int, list[float | None] | None] = {}
    unt_streak: dict[int, list[float | None] | None] = {}

    events: list[GapUndercutEvent] = []
    is_uc_bar = np.zeros(n, dtype=bool)
    last_candidates: list[dict[str, Any]] = []
    next_gap_id = 1

    for i in range(n):
        h_i = float(highs[i])
        l_i = float(lows[i])
        c_i = float(closes[i])
        a_i = float(atr[i])
        if math.isnan(h_i) or math.isnan(l_i) or math.isnan(c_i):
            continue

        atr_valid = (not math.isnan(a_i)) and (a_i > 0.0)
        still_active: list[DrendelGap] = []

        for g in active_list:
            if g.direction == "up":
                prev_state = g.state
                ent_top = g.top
                ent_bot = g.bottom
                gid = g.gap_id
                posture = _close_posture_up(c_i, ent_top, ent_bot)

                # Snapshot candidate / event evaluation BEFORE Rule D/B/C mutates gap
                triggered_sup = False
                triggered_unt = False
                cur_depth: float | None = ((ent_top - l_i) / a_i) if atr_valid else None

                if prev_state == "support":
                    s_hist = sup_streak.get(gid)
                    if i == last and s_hist is not None and atr_valid and cur_depth is not None:
                        last_candidates.append({
                            "gap_id": gid,
                            "prev_state": "support",
                            "day1_date": g.day1_date,
                            "day2_date": g.day2_date,
                            "tested_date": g.tested_date,
                            "touch_count": int(g.touch_count),
                            "shrunk": bool(g.shrunk),
                            "gap_bottom": float(ent_bot),
                            "gap_top": float(ent_top),
                            "gap_orig_top": float(g.orig_top),
                            "gap_pct": float(g.gap_pct),
                            "cur_depth_atr": float(cur_depth),
                            "streak_depths": list(s_hist),
                            "close_posture": posture,
                        })
                    elif i < last and s_hist is not None:
                        s_hist.append(cur_depth)

                    if collect_events and sup_armed.get(gid, False) and cur_depth is not None and cur_depth >= thr:
                        triggered_sup = True
                        sup_armed[gid] = False
                        is_uc_bar[i] = True
                        events.append(
                            GapUndercutEvent(
                                bar=i,
                                date=dates[i],
                                gap_id=gid,
                                prev_gap_state="support",
                                day2_date=g.day2_date,
                                tested_date=g.tested_date,
                                gap_bottom=float(ent_bot),
                                gap_top_entering=float(ent_top),
                                gap_orig_top=float(g.orig_top),
                                gap_pct=float(g.gap_pct),
                                low=float(l_i),
                                close=float(c_i),
                                atr=float(a_i),
                                threshold_atr=thr,
                                depth_atr=float(cur_depth),
                                close_posture=posture,
                            )
                        )
                else:  # prev_state == "untested"
                    u_hist = unt_streak.get(gid)
                    if i == last and u_hist is not None and atr_valid and cur_depth is not None:
                        last_candidates.append({
                            "gap_id": gid,
                            "prev_state": "untested",
                            "day1_date": g.day1_date,
                            "day2_date": g.day2_date,
                            "tested_date": g.tested_date,
                            "touch_count": int(g.touch_count),
                            "shrunk": bool(g.shrunk),
                            "gap_bottom": float(ent_bot),
                            "gap_top": float(ent_top),
                            "gap_orig_top": float(g.orig_top),
                            "gap_pct": float(g.gap_pct),
                            "cur_depth_atr": float(cur_depth),
                            "streak_depths": list(u_hist),
                            "close_posture": posture,
                        })
                    elif i < last and u_hist is not None:
                        u_hist.append(cur_depth)

                    if (
                        collect_events
                        and include_untested
                        and unt_armed.get(gid, False)
                        and cur_depth is not None
                        and cur_depth >= thr
                    ):
                        triggered_unt = True
                        unt_armed[gid] = False
                        is_uc_bar[i] = True
                        events.append(
                            GapUndercutEvent(
                                bar=i,
                                date=dates[i],
                                gap_id=gid,
                                prev_gap_state="untested",
                                day2_date=g.day2_date,
                                tested_date=g.tested_date,
                                gap_bottom=float(ent_bot),
                                gap_top_entering=float(ent_top),
                                gap_orig_top=float(g.orig_top),
                                gap_pct=float(g.gap_pct),
                                low=float(l_i),
                                close=float(c_i),
                                atr=float(a_i),
                                threshold_atr=thr,
                                depth_atr=float(cur_depth),
                                close_posture=posture,
                            )
                        )

                # Rule D: Elimination (Close <= Day 1 Close deletes Gap Up)
                if c_i <= g.bottom:
                    g.active = False
                    g.deleted_bar = i
                    g.deleted_date = dates[i]
                    sup_armed.pop(gid, None)
                    unt_armed.pop(gid, None)
                    sup_streak.pop(gid, None)
                    unt_streak.pop(gid, None)
                    continue

                # Rule B: Intraday test transitions untested -> support
                if l_i <= g.top:
                    g.touch_count += 1
                    if g.state == "untested":
                        g.state = "support"
                        g.tested_bar = i
                        g.tested_date = dates[i]

                # Rule C: Only lower closes inside the gap shrink top (never wicks)
                if c_i < g.top:
                    g.top = float(c_i)
                    g.shrunk = True

                # Arm / re-arm tracking post Rule B/C
                if g.state == "support":
                    unt_armed[gid] = False
                    unt_streak[gid] = None
                    if c_i > g.top:
                        if prev_state == "untested":
                            sup_armed[gid] = True
                            sup_streak[gid] = []
                        else:
                            if not triggered_sup:
                                sup_armed[gid] = True
                            if sup_streak.get(gid) is None:
                                sup_streak[gid] = []
                    else:
                        sup_armed[gid] = False
                        sup_streak[gid] = None
                else:
                    if c_i > g.top:
                        if not triggered_unt:
                            unt_armed[gid] = True
                        if unt_streak.get(gid) is None:
                            unt_streak[gid] = []
                    else:
                        unt_armed[gid] = False
                        unt_streak[gid] = None

                still_active.append(g)

            else:  # direction == "down"
                # Rule D: Close >= Day 1 Close deletes Gap Down
                if c_i >= g.top:
                    g.active = False
                    g.deleted_bar = i
                    g.deleted_date = dates[i]
                    continue

                # Rule B: Intraday test transitions untested -> resistance
                if h_i >= g.bottom:
                    g.touch_count += 1
                    if g.state == "untested":
                        g.state = "resistance"
                        g.tested_bar = i
                        g.tested_date = dates[i]

                # Rule C: Higher close inside gap raises bottom
                if c_i > g.bottom:
                    g.bottom = float(c_i)
                    g.shrunk = True

                still_active.append(g)

        active_list = still_active

        # Rule A: Initial Zone Creation using Day 1 Close and Day 2 Extreme Wick
        if i >= 1:
            c_prev = float(closes[i - 1])
            if not math.isnan(c_prev) and c_prev > 0.0:
                if l_i > c_prev:
                    gp = ((l_i - c_prev) / c_prev) * 100.0
                    g_new = DrendelGap(
                        gap_id=next_gap_id,
                        direction="up",
                        state="untested",
                        day1_bar=i - 1,
                        day1_date=dates[i - 1],
                        day2_bar=i,
                        day2_date=dates[i],
                        day1_close=float(c_prev),
                        orig_top=float(l_i),
                        orig_bottom=float(c_prev),
                        top=float(l_i),
                        bottom=float(c_prev),
                        tested_bar=None,
                        tested_date=None,
                        touch_count=0,
                        shrunk=False,
                        active=True,
                        deleted_bar=None,
                        deleted_date=None,
                        gap_pct=float(gp),
                    )
                    next_gap_id += 1
                    all_gaps.append(g_new)
                    active_list.append(g_new)
                    sup_armed[g_new.gap_id] = False
                    sup_streak[g_new.gap_id] = None
                    is_above_day2 = c_i > l_i
                    unt_armed[g_new.gap_id] = bool(is_above_day2)
                    unt_streak[g_new.gap_id] = [] if is_above_day2 else None
                elif h_i < c_prev:
                    gp = ((c_prev - h_i) / c_prev) * 100.0
                    g_new = DrendelGap(
                        gap_id=next_gap_id,
                        direction="down",
                        state="untested",
                        day1_bar=i - 1,
                        day1_date=dates[i - 1],
                        day2_bar=i,
                        day2_date=dates[i],
                        day1_close=float(c_prev),
                        orig_top=float(c_prev),
                        orig_bottom=float(h_i),
                        top=float(c_prev),
                        bottom=float(h_i),
                        tested_bar=None,
                        tested_date=None,
                        touch_count=0,
                        shrunk=False,
                        active=True,
                        deleted_bar=None,
                        deleted_date=None,
                        gap_pct=float(gp),
                    )
                    next_gap_id += 1
                    all_gaps.append(g_new)
                    active_list.append(g_new)

    active_support = [g for g in active_list if g.direction == "up" and g.state == "support"]
    active_resistance = [g for g in active_list if g.direction == "down" and g.state == "resistance"]
    active_untested = [g for g in active_list if g.state == "untested"]

    gaps_result = DrendelGapsResult(
        n=n,
        all_gaps=all_gaps,
        active_gaps=active_list,
        active_support=active_support,
        active_resistance=active_resistance,
        active_untested=active_untested,
    )

    last_atr = float(atr[last]) if (n > 0 and not math.isnan(float(atr[last])) and float(atr[last]) > 0.0) else None
    compact_active = [
        {
            "gap_id": g.gap_id,
            "direction": g.direction,
            "state": g.state,
            "day2_date": g.day2_date,
            "tested_date": g.tested_date,
            "bottom": round(float(g.bottom), 4),
            "top": round(float(g.top), 4),
            "orig_top": round(float(g.orig_top), 4),
            "orig_bottom": round(float(g.orig_bottom), 4),
            "gap_pct": round(float(g.gap_pct), 2),
            "shrunk": bool(g.shrunk),
            "touch_count": int(g.touch_count),
        }
        for g in sorted(active_list, key=lambda x: x.day2_bar, reverse=True)[:12]
    ]

    latest_state = {
        "uc_gap_atr14": last_atr,
        "uc_gap_any_eligible": bool(last_candidates),
        "uc_gap_candidates": last_candidates,
        "active_support_count": len(active_support),
        "active_untested_count": len(active_untested),
        "active_resistance_count": len(active_resistance),
        "active_gaps": compact_active,
    }
    return gaps_result, events, is_uc_bar, latest_state


def detect_drendel_gaps(
    df: pd.DataFrame,
    lookback_bars: int | None = None,
) -> DrendelGapsResult:
    """Detect all active and historical Drendel Gaps (Untested, Support, Resistance)."""
    if df is None or len(df) == 0:
        return DrendelGapsResult(n=0, all_gaps=[], active_gaps=[], active_support=[], active_resistance=[], active_untested=[])
    work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
    gaps_res, _, _, _ = _step_drendel_gaps(work, collect_events=False)
    return gaps_res


def detect_gap_undercuts(
    df: pd.DataFrame,
    threshold_atr: float = 0.0,
    include_untested: bool = False,
    atr_length: int = 14,
    lookback_bars: int | None = None,
) -> GapUndercutResult:
    """Detect Drendel Support Gap undercuts entering from above (requires close > top before re-arming)."""
    work = df.tail(lookback_bars) if (lookback_bars is not None and df is not None and len(df) > lookback_bars) else df
    gaps_res, events, is_uc_bar, latest_state = _step_drendel_gaps(
        work,
        threshold_atr=threshold_atr,
        include_untested=include_untested,
        atr_length=atr_length,
        collect_events=True,
    )
    last_bar = (len(work) - 1) if (work is not None and len(work) > 0) else -1
    cur_events = [e for e in events if e.bar == last_bar] if last_bar >= 0 else []
    is_cur = bool(last_bar >= 0 and len(is_uc_bar) > 0 and is_uc_bar[-1])
    return GapUndercutResult(
        gaps_result=gaps_res,
        events=events,
        is_undercut_bar=is_uc_bar,
        is_current_undercut=is_cur,
        current_events=cur_events,
        latest_state=latest_state,
    )


def compute_latest_gap_undercut_state(
    df: pd.DataFrame,
    atr_length: int = 14,
    lookback_bars: int | None = 260,
) -> dict[str, Any]:
    """Compute threshold-independent Drendel Gap undercut state for the latest bar of `df`."""
    if df is None or len(df) < 2:
        return _empty_gap_state()
    work = df.tail(lookback_bars) if (lookback_bars is not None and len(df) > lookback_bars) else df
    _, _, _, latest_state = _step_drendel_gaps(
        work,
        threshold_atr=0.0,
        include_untested=False,
        atr_length=atr_length,
        collect_events=False,
    )
    return latest_state


def is_gap_undercut_at_threshold(
    cand: dict[str, Any] | None,
    threshold_atr: float = 0.0,
) -> bool:
    """Exact threshold replay on an eligible Gap Up candidate without re-scanning price bars."""
    if not cand or cand.get("cur_depth_atr") is None:
        return False
    cur_d = float(cand["cur_depth_atr"])
    if math.isnan(cur_d):
        return False

    thr = float(threshold_atr)
    armed = True
    for d_j in cand.get("streak_depths") or []:
        if d_j is None:
            armed = True
            continue
        dv = float(d_j)
        if armed and (not math.isnan(dv)) and dv >= thr:
            armed = False
        else:
            armed = True
    return armed and (cur_d >= thr)


def evaluate_gap_undercut_state(
    gap_state: dict[str, Any] | None,
    threshold_atr: float = 0.0,
    gap_scope: str = "support",
) -> dict[str, Any]:
    """Evaluate cached `uc_gap_state` for a specific `threshold_atr` and `gap_scope`."""
    empty_out = {
        "uc_gap_triggered": False,
        "uc_gap_count": 0,
        "uc_gap_support_count": 0,
        "uc_gap_untested_count": 0,
        "uc_gap_primary": None,
        "uc_gap_max_depth_atr": None,
        "uc_gap_close_posture": None,
        "uc_gap_prev_state": None,
    }
    if not gap_state or not gap_state.get("uc_gap_any_eligible"):
        return empty_out

    scope = (gap_scope or "support").strip().lower()
    allowed_states = {"support"} if scope == "support" else ({"untested"} if scope == "untested" else {"support", "untested"})
    triggered = [
        c
        for c in (gap_state.get("uc_gap_candidates") or [])
        if c.get("prev_state") in allowed_states and is_gap_undercut_at_threshold(c, threshold_atr=threshold_atr)
    ]
    if not triggered:
        return empty_out

    # Priority: confirmed Support Gap over Untested Gap Up, then highest gap_top
    triggered_sorted = sorted(
        triggered,
        key=lambda c: (0 if c.get("prev_state") == "support" else 1, -float(c.get("gap_top") or 0.0)),
    )
    primary = triggered_sorted[0]
    primary_clean = {k: v for k, v in primary.items() if k != "streak_depths"}
    max_depth = max(float(c["cur_depth_atr"]) for c in triggered)
    sup_cnt = sum(1 for c in triggered if c.get("prev_state") == "support")
    unt_cnt = sum(1 for c in triggered if c.get("prev_state") == "untested")

    return {
        "uc_gap_triggered": True,
        "uc_gap_count": len(triggered),
        "uc_gap_support_count": sup_cnt,
        "uc_gap_untested_count": unt_cnt,
        "uc_gap_primary": primary_clean,
        "uc_gap_max_depth_atr": float(max_depth),
        "uc_gap_close_posture": primary_clean.get("close_posture"),
        "uc_gap_prev_state": primary_clean.get("prev_state"),
    }
