"""
Directional Change (DC) Ladder Kernel & Volatility Contraction Scanner (Python 3.13)
Translates TradingView Pine Script `DC Volatility Contractions [DCLadderKernelV7]`.

Recognizes institutional volatility contraction patterns:
  1. Type 1: Bilateral / Symmetrical Swing Contraction (Primary VCP / Coil)
       - Same-direction swing height <= fraction * prior same-direction swing height
       - Opposite-direction swing height <= fraction * prior opposite-direction swing height
       - Optional Volume Contraction filter (Half-over-half, leg-vs-leg, linear regression, SMA20 dry-up)
  2. Type 2: Consecutive Alternate-Leg Funnel
  3. Type 3: Ascending Coil (Flat Top Resistance, Rising Lows)
  4. Type 4: Descending Coil (Flat Bottom Support, Falling Highs)
  5. Type 5: Inside-Bar Compression Runs
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass
class DCPivot:
    bar: int
    date: str
    price: float
    is_high: bool
    conf_bar: int
    body: float = 0.0


@dataclass
class DCSwing:
    p_start: DCPivot
    p_end: DCPivot
    is_up: bool
    height_pts: float
    height_pct: float
    height_atr: float


@dataclass
class ContractionPattern:
    type_code: int  # 1..5
    type_name: str
    conf_bar: int
    conf_date: str
    age_bars: int
    max_ratio: float
    detail: str
    box_start_bar: int
    box_start_date: str
    box_end_bar: int
    box_end_date: str
    box_top: float
    box_bottom: float
    is_active: bool
    r_same: Optional[float] = None
    r_opp: Optional[float] = None
    vol_ratio: Optional[float] = None
    vol_ok: bool = True
    pivots: List[Dict[str, Any]] = field(default_factory=list)


def compute_atr(df: pd.DataFrame, length: int = 14) -> np.ndarray:
    """Computes TradingView-matching ATR using Wilder's RMA."""
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    close = df["close"].to_numpy(dtype=np.float64)
    n = len(df)
    if n == 0:
        return np.array([], dtype=np.float64)

    tr = np.zeros(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))

    atr = np.zeros(n, dtype=np.float64)
    alpha = 1.0 / length
    atr[0] = tr[0]
    for i in range(1, n):
        atr[i] = alpha * tr[i] + (1.0 - alpha) * atr[i - 1]
    return atr


def compute_dc_pivots(
    df: pd.DataFrame,
    theta_mult: float = 1.20,
    eq_tol: float = 0.02,
    struct_confirm: bool = True,
    intrabar: bool = True,
) -> Tuple[List[DCPivot], np.ndarray, Dict[str, Any]]:
    """
    Executes DCLadderKernelV7 directional change pivot tracking on an OHLCV DataFrame.
    Returns:
      (confirmed_pivots, atr_array, developing_pivot_state)
    """
    n = len(df)
    if n < 2:
        return [], np.array([], dtype=np.float64), {}

    atr = compute_atr(df, 14)
    high = df["high"].to_numpy(dtype=np.float64)
    low = df["low"].to_numpy(dtype=np.float64)
    opn = df["open"].to_numpy(dtype=np.float64)
    cls = df["close"].to_numpy(dtype=np.float64)

    dates = [str(d)[:10] for d in df.index]

    pivots: List[DCPivot] = []
    dir_state = 0  # 0: bootstrap, +1: tracking high, -1: tracking low
    ext_p = np.nan
    ext_b = -1
    ext_body = np.nan

    up_e = np.nan
    up_b = -1
    up_body = np.nan
    dn_e = np.nan
    dn_b = -1
    dn_body = np.nan

    def f_hi_first(d: int, i: int) -> bool:
        if cls[i] < opn[i]:
            return True
        if cls[i] > opn[i]:
            return False
        return d == -1

    for i in range(n):
        if i == 0 or np.isnan(atr[i]) or atr[i] <= 0:
            continue

        th = theta_mult * atr[i]
        hh1 = high[i] > high[i - 1] + eq_tol
        ll1 = low[i] < low[i - 1] - eq_tol
        body_hi = max(opn[i], cls[i])
        body_lo = min(opn[i], cls[i])
        up_src = high[i] if intrabar else cls[i]
        dn_src = low[i] if intrabar else cls[i]

        if dir_state == 0:
            if np.isnan(up_e) or high[i] > up_e:
                up_e = high[i]
                up_b = i
                up_body = body_hi
            if np.isnan(dn_e) or low[i] < dn_e:
                dn_e = low[i]
                dn_b = i
                dn_body = body_lo

            if up_e - dn_src >= th and (not struct_confirm or ll1):
                pivots.append(DCPivot(bar=up_b, date=dates[up_b], price=float(up_e), is_high=True, conf_bar=i, body=float(up_body)))
                dir_state = -1
                ext_p = low[i]
                ext_b = i
                ext_body = body_lo
            elif up_src - dn_e >= th and (not struct_confirm or hh1):
                pivots.append(DCPivot(bar=dn_b, date=dates[dn_b], price=float(dn_e), is_high=False, conf_bar=i, body=float(dn_body)))
                dir_state = 1
                ext_p = high[i]
                ext_b = i
                ext_body = body_hi

        elif dir_state == 1:
            new_high = high[i] > ext_p
            if new_high:
                ext_p = high[i]
                ext_b = i
                ext_body = body_hi
            elif ext_b == i:
                ext_body = body_hi

            order_ok = (not struct_confirm) or (f_hi_first(1, i) if new_high else True)
            if (not struct_confirm or ll1) and order_ok and (ext_p - dn_src >= th):
                pivots.append(DCPivot(bar=ext_b, date=dates[ext_b], price=float(ext_p), is_high=True, conf_bar=i, body=float(ext_body)))
                dir_state = -1
                ext_p = low[i]
                ext_b = i
                ext_body = body_lo

        else:  # dir_state == -1
            new_low = low[i] < ext_p
            if new_low:
                ext_p = low[i]
                ext_b = i
                ext_body = body_lo
            elif ext_b == i:
                ext_body = body_lo

            order_ok2 = (not struct_confirm) or ((not f_hi_first(-1, i)) if new_low else True)
            if (not struct_confirm or hh1) and order_ok2 and (up_src - ext_p >= th):
                pivots.append(DCPivot(bar=ext_b, date=dates[ext_b], price=float(ext_p), is_high=False, conf_bar=i, body=float(ext_body)))
                dir_state = 1
                ext_p = high[i]
                ext_b = i
                ext_body = body_hi

    dev_state = {
        "dir": dir_state,
        "price": float(ext_p) if not np.isnan(ext_p) else None,
        "bar": int(ext_b) if ext_b >= 0 else None,
        "date": dates[ext_b] if ext_b >= 0 and ext_b < len(dates) else None,
        "body": float(ext_body) if not np.isnan(ext_body) else None,
    }
    return pivots, atr, dev_state


def _measure_swing_height(p_start: float, p_end: float, atr_val: float, unit: str = "Percentage (%)") -> float:
    diff = abs(p_end - p_start)
    if unit == "Percentage (%)":
        return (diff / p_start * 100.0) if p_start > 0 else 0.0
    elif unit == "ATR Multiples":
        return (diff / atr_val) if atr_val > 0 else 0.0
    return diff


def _eval_volume_contraction(
    df: pd.DataFrame,
    start_bar: int,
    end_bar: int,
    mode: str = "Half-over-Half (2nd Half < 1st Half)",
    max_ratio: float = 1.0,
    mid_bar: Optional[int] = None,
) -> Tuple[bool, float, str]:
    if "volume" not in df.columns or end_bar <= start_bar:
        return True, 1.0, "Vol: N/A"

    vol = df["volume"].iloc[start_bar : end_bar + 1].to_numpy(dtype=np.float64)
    span = len(vol)
    if span < 2:
        return True, 1.0, "Vol: N/A"

    if mode == "Half-over-Half (2nd Half < 1st Half)":
        half = max(1, span // 2)
        v1 = vol[:half].mean()
        v2 = vol[-half:].mean()
        ratio = float(v2 / v1) if v1 > 0 else 1.0
        shrink_pct = (1.0 - ratio) * 100.0
        ok = ratio <= max_ratio
        tag = f"{shrink_pct:.0f}% dry-up" if shrink_pct >= 0 else f"+{-shrink_pct:.0f}% exp"
        return ok, ratio, f"Vol: {ratio:.2f}x ({tag})"

    elif mode == "Recent Leg vs Prior Leg":
        off_mid = max(1, end_bar - mid_bar) if mid_bar is not None else span // 2
        n_recent = min(span - 1, off_mid)
        n_prior = span - n_recent
        if n_recent > 0 and n_prior > 0:
            v_recent = vol[-n_recent:].mean()
            v_prior = vol[:n_prior].mean()
            ratio = float(v_recent / v_prior) if v_prior > 0 else 1.0
            shrink_pct = (1.0 - ratio) * 100.0
            ok = ratio <= max_ratio
            tag = f"{shrink_pct:.0f}% dry-up" if shrink_pct >= 0 else f"+{-shrink_pct:.0f}% exp"
            return ok, ratio, f"Vol Leg: {ratio:.2f}x ({tag})"
        return True, 1.0, "Vol: N/A"

    elif mode == "Linear Regression (Negative Slope)":
        x = np.arange(span, dtype=np.float64)
        cov = np.cov(x, vol)
        slope = float(cov[0, 1] / cov[0, 0]) if cov[0, 0] != 0 else 0.0
        ok = slope < 0
        return ok, slope, f"Vol Slope: {'Declining 📉' if slope < 0 else 'Rising 📈'}"

    elif mode == "Volume Dry-up vs 20 SMA":
        v_sma = float(df["volume"].rolling(20, min_periods=5).mean().iloc[end_bar])
        v_recent = float(vol[-min(span, 5):].mean())
        ratio = float(v_recent / v_sma) if v_sma > 0 else 1.0
        ok = ratio <= max_ratio
        return ok, ratio, f"Vol/SMA20: {ratio:.2f}x"

    return True, 1.0, ""


def _is_pattern_actively_coiling(
    df: pd.DataFrame,
    conf_bar: int,
    box_bottom: float,
    box_top: float,
    current_close: float,
    current_atr: float,
    tol_pct: float = 0.015,
) -> bool:
    """
    Validates whether price is actively coiling within the pattern range:
    1. Current close must be within the coil range (or within a tight 1.5% buffer of boundaries).
    2. Price must NOT have broken out (closed > box_top * 1.015) or broken down (closed < box_bottom * 0.985)
       on ANY bar from conf_bar to the current bar.
    """
    tol_high = max(box_top * tol_pct, 0.15 * current_atr)
    tol_low = max(box_bottom * tol_pct, 0.15 * current_atr)
    ceil_limit = box_top + tol_high
    floor_limit = box_bottom - tol_low

    if current_close > ceil_limit or current_close < floor_limit:
        return False

    closes = df["close"].to_numpy(dtype=np.float64)
    total_bars = len(closes)
    for b in range(max(0, conf_bar), total_bars):
        if closes[b] > ceil_limit or closes[b] < floor_limit:
            return False

    return True


def evaluate_contractions(
    df: pd.DataFrame,
    pivots: List[DCPivot],
    atr: np.ndarray,
    t1_fraction: float = 0.85,
    t1_consec: int = 1,
    t1_unit: str = "Percentage (%)",
    vol_filter: bool = False,
    vol_mode: str = "Half-over-Half (2nd Half < 1st Half)",
    vol_max_ratio: float = 1.0,
    t2_enable: bool = True,
    t2_legs: int = 3,
    t2_fraction: float = 0.75,
    t3_enable: bool = True,
    t4_enable: bool = True,
    t34_flat_tol: float = 0.35,
    t5_enable: bool = True,
    t5_min_bars: int = 2,
    max_age_bars: int = 8,
) -> List[ContractionPattern]:
    """
    Evaluates confirmed pivots and bar data for all 5 contraction types.
    Returns all historical contraction patterns detected, with newest first.
    """
    if len(pivots) < 4 or len(df) == 0:
        return []

    dates = [str(d)[:10] for d in df.index]
    total_bars = len(df)
    current_close = float(df["close"].iloc[-1])
    current_atr = float(atr[-1]) if len(atr) > 0 and not np.isnan(atr[-1]) else 1.0

    patterns: List[ContractionPattern] = []

    # Iterate through confirmed pivot history from newest to oldest
    # P[0] is pivots[-1], P[1] is pivots[-2], etc.
    # To check each pivot point as it confirmed historically:
    nPiv = len(pivots)
    for p_idx in range(nPiv - 1, 3, -1):
        p_sub = pivots[: p_idx + 1]
        p0 = p_sub[-1]
        p1 = p_sub[-2]
        cb = p0.conf_bar
        c_date = dates[cb]
        age = total_bars - 1 - cb
        if age > max_age_bars:
            break

        c_atr = float(atr[cb]) if cb < len(atr) and not np.isnan(atr[cb]) else current_atr

        # ---------------------------------------------------------------------
        # 1. TYPE 1: BILATERAL SWING CONTRACTION
        # ---------------------------------------------------------------------
        pivots_needed = 2 * t1_consec + 2
        if len(p_sub) >= pivots_needed:
            t1_valid = True
            details: List[str] = []
            max_r = 0.0

            for step in range(1, t1_consec + 1):
                s_same0 = 2 * (step - 1)
                s_same1 = 2 * step
                s_opp0 = 2 * (step - 1) + 1
                s_opp1 = 2 * step + 1

                pS0_a = p_sub[-(s_same0 + 1)]
                pS0_b = p_sub[-(s_same0 + 2)]
                pS1_a = p_sub[-(s_same1 + 1)]
                pS1_b = p_sub[-(s_same1 + 2)]

                pO0_a = p_sub[-(s_opp0 + 1)]
                pO0_b = p_sub[-(s_opp0 + 2)]
                pO1_a = p_sub[-(s_opp1 + 1)]
                pO1_b = p_sub[-(s_opp1 + 2)]

                h_same0 = _measure_swingHeight(pS0_b.price, pS0_a.price, c_atr, t1_unit)
                h_same1 = _measure_swingHeight(pS1_b.price, pS1_a.price, c_atr, t1_unit)
                h_opp0 = _measure_swingHeight(pO0_b.price, pO0_a.price, c_atr, t1_unit)
                h_opp1 = _measure_swingHeight(pO1_b.price, pO1_a.price, c_atr, t1_unit)

                if h_same1 <= 0 or h_opp1 <= 0:
                    t1_valid = False
                    break

                r_same = h_same0 / h_same1
                r_opp = h_opp0 / h_opp1

                if r_same > t1_fraction or r_opp > t1_fraction:
                    t1_valid = False
                    break

                max_r = max(max_r, max(r_same, r_opp))
                same_dir_name = "Up" if p0.is_high else "Dn"
                opp_dir_name = "Dn" if p0.is_high else "Up"
                step_tag = f"Step {step}: " if t1_consec > 1 else ""
                details.append(
                    f"{step_tag}{same_dir_name} {r_same:.2f}x ({(1.0 - r_same)*100:.0f}% shrink), {opp_dir_name} {r_opp:.2f}x ({(1.0 - r_opp)*100:.0f}% shrink)"
                )

            box_back = 2 * t1_consec + 2
            b_old_piv = p_sub[-box_back]
            b_mid_piv = p_sub[-3]

            vol_ok, vol_ratio, vol_info = _eval_volume_contraction(df, b_old_piv.bar, cb, vol_mode, vol_max_ratio, b_mid_piv.bar)
            if vol_filter and not vol_ok:
                t1_valid = False

            if t1_valid:
                p_window = p_sub[-box_back:]
                box_top = max(p.price for p in p_window)
                box_bottom = min(p.price for p in p_window)
                is_active = _is_pattern_actively_coiling(df, cb, box_bottom, box_top, current_close, current_atr)

                detail_str = " · ".join(details)
                if vol_info:
                    detail_str += f" · {vol_info}"

                patterns.append(
                    ContractionPattern(
                        type_code=1,
                        type_name=f"Type 1: Symmetrical ({t1_consec}N)",
                        conf_bar=cb,
                        conf_date=c_date,
                        age_bars=age,
                        max_ratio=round(max_r, 2),
                        detail=detail_str,
                        box_start_bar=b_old_piv.bar,
                        box_start_date=dates[b_old_piv.bar],
                        box_end_bar=total_bars - 1,
                        box_end_date=dates[-1],
                        box_top=round(box_top, 2),
                        box_bottom=round(box_bottom, 2),
                        is_active=is_active,
                        r_same=round(r_same, 2),
                        r_opp=round(r_opp, 2),
                        vol_ratio=round(vol_ratio, 2) if vol_ratio is not None else None,
                        vol_ok=vol_ok,
                        pivots=[{"bar": p.bar, "price": p.price, "is_high": p.is_high, "date": p.date} for p in p_window],
                    )
                )

        # ---------------------------------------------------------------------
        # 2. TYPE 2: CONSECUTIVE ALTERNATE-LEG FUNNEL
        # ---------------------------------------------------------------------
        if t2_enable and len(p_sub) >= t2_legs + 1:
            t2_valid = True
            for leg in range(t2_legs - 1):
                pA = p_sub[-(leg + 1)]
                pB = p_sub[-(leg + 2)]
                pC = p_sub[-(leg + 3)]
                h_curr = _measure_swing_height(pB.price, pA.price, c_atr, t1_unit)
                h_prev = _measure_swing_height(pC.price, pB.price, c_atr, t1_unit)
                if h_prev <= 0 or h_curr > t2_fraction * h_prev:
                    t2_valid = False
                    break

            if t2_valid:
                p_earliest = p_sub[-(t2_legs + 1)]
                p_win = p_sub[-(t2_legs + 1) :]
                # For funnel, the active coil compression is defined by the contracting consolidation legs
                p_contracting = p_win[-3:] if len(p_win) >= 3 else p_win
                b_top = max(p.price for p in p_contracting)
                b_bot = min(p.price for p in p_contracting)
                is_active = _is_pattern_actively_coiling(df, cb, b_bot, b_top, current_close, current_atr)

                patterns.append(
                    ContractionPattern(
                        type_code=2,
                        type_name=f"Type 2: Alternate Funnel ({t2_legs} legs)",
                        conf_bar=cb,
                        conf_date=c_date,
                        age_bars=age,
                        max_ratio=round(t2_fraction, 2),
                        detail=f"{t2_legs} consecutive legs shrinking <= {t2_fraction:.2f}x",
                        box_start_bar=p_earliest.bar,
                        box_start_date=dates[p_earliest.bar],
                        box_end_bar=total_bars - 1,
                        box_end_date=dates[-1],
                        box_top=round(b_top, 2),
                        box_bottom=round(b_bot, 2),
                        is_active=is_active,
                        pivots=[{"bar": p.bar, "price": p.price, "is_high": p.is_high, "date": p.date} for p in p_win],
                    )
                )

        # ---------------------------------------------------------------------
        # 3. TYPE 3: ASCENDING COIL (FLAT TOP RESISTANCE)
        # ---------------------------------------------------------------------
        if t3_enable and len(p_sub) >= 4:
            idx_hi0 = -1 if p0.is_high else -2
            idx_hi1 = -3 if p0.is_high else -4
            idx_lo0 = -2 if p0.is_high else -1
            idx_lo1 = -4 if p0.is_high else -3

            pH0, pH1 = p_sub[idx_hi0].price, p_sub[idx_hi1].price
            pL0, pL1 = p_sub[idx_lo0].price, p_sub[idx_lo1].price

            flat_diff = abs(pH0 - pH1)
            flat_top = flat_diff <= t34_flat_tol * c_atr
            rising_lows = pL0 > pL1 + 0.10 * c_atr

            h_dn_recent = abs(pH0 - pL0)
            h_dn_prior = abs(pH1 - pL1)
            dn_contract = h_dn_prior > 0 and (h_dn_recent / h_dn_prior) <= t1_fraction

            if flat_top and rising_lows and dn_contract:
                r_ratio = h_dn_recent / h_dn_prior
                b_start = min(p_sub[idx_hi1].bar, p_sub[idx_lo1].bar)
                b_top = max(pH0, pH1)
                b_bot = min(pL0, pL1)
                is_active = _is_pattern_actively_coiling(df, cb, b_bot, b_top, current_close, current_atr)

                patterns.append(
                    ContractionPattern(
                        type_code=3,
                        type_name="Type 3: Ascending Coil",
                        conf_bar=cb,
                        conf_date=c_date,
                        age_bars=age,
                        max_ratio=round(r_ratio, 2),
                        detail=f"Flat Top at {(pH0+pH1)/2:.2f} · Higher Lows · Down-leg {r_ratio:.2f}x",
                        box_start_bar=b_start,
                        box_start_date=dates[b_start],
                        box_end_bar=total_bars - 1,
                        box_end_date=dates[-1],
                        box_top=round(b_top, 2),
                        box_bottom=round(b_bot, 2),
                        is_active=is_active,
                        pivots=[{"bar": p.bar, "price": p.price, "is_high": p.is_high, "date": p.date} for p in p_sub[-4:]],
                    )
                )

        # ---------------------------------------------------------------------
        # 4. TYPE 4: DESCENDING COIL (FLAT BOTTOM SUPPORT)
        # ---------------------------------------------------------------------
        if t4_enable and len(p_sub) >= 4:
            idx_lo0 = -1 if not p0.is_high else -2
            idx_lo1 = -3 if not p0.is_high else -4
            idx_hi0 = -2 if not p0.is_high else -1
            idx_hi1 = -4 if not p0.is_high else -3

            pL0, pL1 = p_sub[idx_lo0].price, p_sub[idx_lo1].price
            pH0, pH1 = p_sub[idx_hi0].price, p_sub[idx_hi1].price

            flat_diff = abs(pL0 - pL1)
            flat_bot = flat_diff <= t34_flat_tol * c_atr
            falling_highs = pH0 < pH1 - 0.10 * c_atr

            h_up_recent = abs(pH0 - pL0)
            h_up_prior = abs(pH1 - pL1)
            up_contract = h_up_prior > 0 and (h_up_recent / h_up_prior) <= t1_fraction

            if flat_bot and falling_highs and up_contract:
                r_ratio = h_up_recent / h_up_prior
                b_start = min(p_sub[idx_hi1].bar, p_sub[idx_lo1].bar)
                b_top = max(pH0, pH1)
                b_bot = min(pL0, pL1)
                is_active = _is_pattern_actively_coiling(df, cb, b_bot, b_top, current_close, current_atr)

                patterns.append(
                    ContractionPattern(
                        type_code=4,
                        type_name="Type 4: Descending Coil",
                        conf_bar=cb,
                        conf_date=c_date,
                        age_bars=age,
                        max_ratio=round(r_ratio, 2),
                        detail=f"Flat Bottom at {(pL0+pL1)/2:.2f} · Lower Highs · Up-leg {r_ratio:.2f}x",
                        box_start_bar=b_start,
                        box_start_date=dates[b_start],
                        box_end_bar=total_bars - 1,
                        box_end_date=dates[-1],
                        box_top=round(b_top, 2),
                        box_bottom=round(b_bot, 2),
                        is_active=is_active,
                        pivots=[{"bar": p.bar, "price": p.price, "is_high": p.is_high, "date": p.date} for p in p_sub[-4:]],
                    )
                )

    # -------------------------------------------------------------------------
    # 5. TYPE 5: INSIDE-BAR COMPRESSION RUNS
    # -------------------------------------------------------------------------
    if t5_enable and total_bars >= t5_min_bars + 1:
        highs = df["high"].to_numpy(dtype=np.float64)
        lows = df["low"].to_numpy(dtype=np.float64)
        run_len = 0
        mother_bar = -1
        for i in range(total_bars - 1, 0, -1):
            if highs[i] <= highs[i - 1] and lows[i] >= lows[i - 1]:
                run_len += 1
                mother_bar = i - 1
            else:
                break
        if run_len >= t5_min_bars and mother_bar >= 0:
            sw_hi = float(highs[mother_bar])
            sw_lo = float(lows[mother_bar])
            patterns.append(
                ContractionPattern(
                    type_code=5,
                    type_name="Type 5: Inside-Bar Coil",
                    conf_bar=total_bars - 1,
                    conf_date=dates[-1],
                    age_bars=0,
                    max_ratio=round((sw_hi - sw_lo) / current_atr, 2),
                    detail=f"{run_len} inside bars in range [{sw_lo:.2f} - {sw_hi:.2f}]",
                    box_start_bar=mother_bar,
                    box_start_date=dates[mother_bar],
                    box_end_bar=total_bars - 1,
                    box_end_date=dates[-1],
                    box_top=round(sw_hi, 2),
                    box_bottom=round(sw_lo, 2),
                    is_active=True,
                )
            )

    # Sort newest confirmed pattern first
    patterns.sort(key=lambda p: (p.age_bars, p.type_code))
    return patterns


# Alias for internal helper
_measure_swingHeight = _measure_swing_height


def scan_stock_contraction(
    df: pd.DataFrame,
    theta_mult: float = 1.20,
    t1_fraction: float = 0.85,
    t1_consec: int = 1,
    vol_filter: bool = False,
    max_age_bars: int = 8,
    active_only: bool = True,
) -> Optional[Dict[str, Any]]:
    """
    Scans a single stock's OHLCV DataFrame to check if it is currently contracting.
    Returns None if not actively coiling (or if broken out), or a structured dict with pattern details.
    """
    if df is None or len(df) < 30:
        return None

    # Slice to last 300 bars for performance
    df_eval = df.tail(300) if len(df) > 300 else df
    pivots, atr, dev_state = compute_dc_pivots(df_eval, theta_mult=theta_mult)
    if len(pivots) < 4:
        return None

    patterns = evaluate_contractions(
        df_eval,
        pivots,
        atr,
        t1_fraction=t1_fraction,
        t1_consec=t1_consec,
        vol_filter=vol_filter,
        max_age_bars=max_age_bars,
    )

    if not patterns:
        return None

    # Pick the most prominent active pattern (preferably Type 1, or newest active)
    active_patterns = [p for p in patterns if p.is_active]
    if active_only and not active_patterns:
        return None

    primary = active_patterns[0] if active_patterns else patterns[0]

    return {
        "is_contracting": bool(primary.is_active),
        "type_code": primary.type_code,
        "type_name": primary.type_name,
        "age_bars": primary.age_bars,
        "conf_date": primary.conf_date,
        "max_ratio": primary.max_ratio,
        "r_same": primary.r_same,
        "r_opp": primary.r_opp,
        "detail": primary.detail,
        "box": {
            "start_date": primary.box_start_date,
            "end_date": primary.box_end_date,
            "top": primary.box_top,
            "bottom": primary.box_bottom,
        },
        "is_active": primary.is_active,
        "patterns_count": len(patterns),
        "dev_swing": dev_state,
    }


# In-memory RAM cache for universe contraction results
_UNIVERSE_CONTRACTIONS_CACHE: Optional[Tuple[float, Dict[str, Any]]] = None


def scan_universe_contractions(
    symbols: Optional[List[str]] = None,
    fraction: float = 0.85,
    consec: int = 1,
    vol_filter: bool = False,
    max_age_bars: int = 8,
    active_only: bool = True,
    cache_ttl_sec: float = 300.0,
    force_refresh: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Scans the institutional active stock universe for contracting stocks.
    Thread-safe and cached for `cache_ttl_sec` seconds (default 5 minutes).
    """
    global _UNIVERSE_CONTRACTIONS_CACHE
    now = time.time()
    if not force_refresh and _UNIVERSE_CONTRACTIONS_CACHE is not None:
        cached_time, cached_res = _UNIVERSE_CONTRACTIONS_CACHE
        if now - cached_time < cache_ttl_sec:
            if symbols is None:
                return cached_res
            return {s: cached_res[s] for s in symbols if s in cached_res}

    import datastore
    import serve_watchlist

    if symbols is None:
        active_set = serve_watchlist.get_active_universe_symbols()
        import universe as uni

        target_syms = sorted([s for s in active_set if not uni.is_future(s) and s not in serve_watchlist._ETF_SET and s not in serve_watchlist.SPDR_ETF_META])
    else:
        target_syms = symbols

    def _scan_single(sym: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        try:
            df = datastore.load_bars(sym)
            if df is None or len(df) < 30:
                return None
            res = scan_stock_contraction(
                df,
                t1_fraction=fraction,
                t1_consec=consec,
                vol_filter=vol_filter,
                max_age_bars=max_age_bars,
                active_only=active_only,
            )
            if res and res.get("is_contracting") and res.get("is_active"):
                return sym, res
        except Exception:
            pass
        return None

    results: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for item in ex.map(_scan_single, target_syms):
            if item:
                results[item[0]] = item[1]

    _UNIVERSE_CONTRACTIONS_CACHE = (now, results)
    return results
