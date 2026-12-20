"""swing_struct — Exact causal Python port of `pine/DCLadderStruct.pine` (DCLadderStructV6).

Consumes `swing_pivots.PivotBook` to classify market structure into:
  - UPTREND (HH + HL, including developing-bar early regime lock)
  - DOWNTREND (LL + LH, including developing-bar early regime lock)
  - Ranges (CONTRACTING, EXPANDING, ASC RANGE, DESC RANGE, EQH+LL, HH+EQL, FLAT BOX)

Faithfully preserves all DCLadderStructV6 rules:
  1. Equal-extreme tolerance (`prot ± eqL`) on the developing-side death check.
  2. General alive-trend rule: while `kind != 0`, interim EQH/EQL/HL/LH pivots
     do not rename a living trend away from UPTREND/DOWNTREND until structure breaks.
  3. Latched equal band (`eqBand`) measured when the developing extreme moves, so
     moving ATR cannot falsely break an unchanged price level.
  4. `prot` never moves against the trend.
  5. EQ inheritance (`EQL` after `HL` -> `HL`; `EQH` after `LH` -> `LH`) in genesis checks.
  6. Early regime lock off the developing candle's extreme (`extP > lastHigh + eqL`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

import swing_pivots as sp
import undercut_detectors

# ── Regime & State Constants (DCLadderStructV6) ───────────────────────────────
REG_UNDEFINED = 0
REG_UPTREND = 1
REG_DOWNTREND = 2
REG_CONTRACTING = 3
REG_EXPANDING = 4
REG_ASC_RANGE = 5
REG_DESC_RANGE = 6
REG_EQH_LL = 7
REG_HH_EQL = 8
REG_FLAT_BOX = 9

KIND_NONE = 0
KIND_UP = 1
KIND_DOWN = -1

PHASE_NONE = 0
PHASE_IMPULSE = 1
PHASE_PULLBACK = 2

_REGIME_NAMES = {
    REG_UNDEFINED: "UNDEFINED",
    REG_UPTREND: "UPTREND",
    REG_DOWNTREND: "DOWNTREND",
    REG_CONTRACTING: "CONTRACTING RANGE",
    REG_EXPANDING: "EXPANDING RANGE",
    REG_ASC_RANGE: "ASC RANGE (EQH+HL)",
    REG_DESC_RANGE: "DESC RANGE (LH+EQL)",
    REG_EQH_LL: "RANGE (EQH+LL)",
    REG_HH_EQL: "RANGE (HH+EQL)",
    REG_FLAT_BOX: "FLAT BOX",
}


def regime_name(code: int) -> str:
    """Map integer regime code to DCLadderStructV6 regime string."""
    return _REGIME_NAMES.get(int(code), "UNDEFINED")


def phase_name(code: int) -> str:
    """Map integer phase code to human label."""
    if code == PHASE_IMPULSE:
        return "Impulse"
    if code == PHASE_PULLBACK:
        return "Pullback"
    return "None"


def _pv(pb: sp.PivotBook, tier: int, back: int) -> tuple[float, bool, int | None]:
    rec = pb.pivot_at(tier, back)
    if rec is None:
        return math.nan, False, None
    return float(rec[0]), bool(rec[3]), int(rec[1])


def _grid(
    h_a: float,
    h_b: float,
    l_a: float,
    l_b: float,
    newest_is_hi: bool,
    eq_tol: float,
    prev_regime: int,
    kind: int,
    h_c: float,
    l_c: float,
) -> int:
    """Verbatim port of `DCLadderStructV6.f_grid`."""
    hi_d = 1 if h_a > h_b + eq_tol else (-1 if h_a < h_b - eq_tol else 0)
    lo_d = 1 if l_a > l_b + eq_tol else (-1 if l_a < l_b - eq_tol else 0)
    if hi_d == 0 and not math.isnan(h_c) and h_b < h_c - eq_tol:
        hi_d = -1
    if lo_d == 0 and not math.isnan(l_c) and l_b > l_c + eq_tol:
        lo_d = 1

    eq_cont = (
        REG_DOWNTREND
        if (hi_d == 0 and lo_d == -1 and kind == KIND_DOWN)
        else (REG_UPTREND if (hi_d == 1 and lo_d == 0 and kind == KIND_UP) else 0)
    )
    if eq_cont != 0:
        return eq_cont
    if hi_d == 1 and lo_d == 1:
        return REG_UPTREND if newest_is_hi else prev_regime
    if hi_d == -1 and lo_d == -1:
        return prev_regime if newest_is_hi else REG_DOWNTREND
    if hi_d == -1 and lo_d == 1:
        return REG_CONTRACTING
    if hi_d == 1 and lo_d == -1:
        return REG_EXPANDING
    if hi_d == 0 and lo_d == 1:
        return REG_ASC_RANGE
    if hi_d == -1 and lo_d == 0:
        return REG_DESC_RANGE
    if hi_d == 0 and lo_d == -1:
        return REG_EQH_LL
    if hi_d == 1 and lo_d == 0:
        return REG_HH_EQL
    return REG_FLAT_BOX


class StructBook:
    """Multi-tier DCLadderStructV6 state machine consuming `swing_pivots.PivotBook`."""

    def __init__(self, n_tiers: int = 1) -> None:
        self.n_tiers = max(1, min(6, int(n_tiers)))
        n = self.n_tiers
        self.regime: list[int] = [REG_UNDEFINED] * n
        self.prev_regime: list[int] = [REG_UNDEFINED] * n
        self.kind: list[int] = [KIND_NONE] * n
        self.phase: list[int] = [PHASE_NONE] * n
        self.legs: list[int] = [0] * n
        self.prot: list[float] = [math.nan] * n
        self.imp_orig: list[float] = [math.nan] * n
        self.imp_ext: list[float] = [math.nan] * n
        self.retr_conf: list[float] = [math.nan] * n
        self.retr_live: list[float] = [math.nan] * n
        self.dev_reg: list[int] = [REG_UNDEFINED] * n
        self.term_hi_p: list[float] = [math.nan] * n
        self.term_hi_b: list[int | None] = [None] * n
        self.term_lo_p: list[float] = [math.nan] * n
        self.term_lo_b: list[int | None] = [None] * n
        self.leg_locked: list[bool] = [False] * n
        self.last_ext: list[float] = [math.nan] * n
        self.eq_band: list[float] = [math.nan] * n
        self.last_origin_p: list[float] = [math.nan] * n
        self.last_origin_b: list[int | None] = [None] * n

    def struct_tick(
        self,
        pb: sp.PivotBook,
        high: float,
        low: float,
        close: float,
        conf_mask: int,
        dev_mask: int,
        eq_tol: float,
        intrabar: bool = True,
    ) -> tuple[int, int, int]:
        """Advance all tiers by one bar after `pb.pivot_tick`.

        Returns `(chg_mask, trans_mask, death_mask)`.
        """
        chg_mask = 0
        trans_mask = 0
        death_mask = 0
        up_src = high if intrabar else close
        dn_src = low if intrabar else close

        # 1) Death check + 2) Confirmed-pivot regime & continuity pass
        for t in range(self.n_tiers):
            t_bit = 1 << t
            ex_now = pb.ext_p[t]
            eq_piv = eq_tol if math.isnan(self.eq_band[t]) else self.eq_band[t]
            if math.isnan(self.last_ext[t]) or (not math.isnan(ex_now) and ex_now != self.last_ext[t]):
                self.last_ext[t] = ex_now
                self.eq_band[t] = eq_tol
            eq_l = eq_tol if math.isnan(self.eq_band[t]) else self.eq_band[t]

            dd_t = pb.dir[t]
            hi_t = max(up_src, ex_now) if (dd_t == 1 and not math.isnan(ex_now)) else up_src
            lo_t = min(dn_src, ex_now) if (dd_t == -1 and not math.isnan(ex_now)) else dn_src

            if self.kind[t] == KIND_UP and not math.isnan(self.prot[t]) and lo_t < self.prot[t] - eq_l:
                self.kind[t] = KIND_NONE
                death_mask |= t_bit
            if self.kind[t] == KIND_DOWN and not math.isnan(self.prot[t]) and hi_t > self.prot[t] + eq_l:
                self.kind[t] = KIND_NONE
                death_mask |= t_bit

            if sp.bit_get(conf_mask, t):
                p0, hi0, b0 = _pv(pb, t, 0)
                p1, _hi1, _b1 = _pv(pb, t, 1)
                p2, _hi2, _b2 = _pv(pb, t, 2)
                p3, _hi3, _b3 = _pv(pb, t, 3)
                p4, _hi4, _b4 = _pv(pb, t, 4)
                p5, _hi5, _b5 = _pv(pb, t, 5)

                if hi0 and (math.isnan(self.term_hi_p[t]) or p0 > self.term_hi_p[t]):
                    self.term_hi_p[t] = p0
                    self.term_hi_b[t] = b0
                if (not hi0) and (math.isnan(self.term_lo_p[t]) or p0 < self.term_lo_p[t]):
                    self.term_lo_p[t] = p0
                    self.term_lo_b[t] = b0

                if pb.cnt[t] >= 4:
                    h_a = p0 if hi0 else p1
                    h_b = p2 if hi0 else p3
                    l_a = p1 if hi0 else p0
                    l_b = p3 if hi0 else p2
                    h_c = p4 if hi0 else p5
                    l_c = p5 if hi0 else p4

                    rg = _grid(h_a, h_b, l_a, l_b, hi0, eq_piv, self.regime[t], self.kind[t], h_c, l_c)
                    self.regime[t] = rg

                    kd = self.kind[t]
                    if rg == REG_UPTREND and kd != KIND_UP:
                        self.kind[t] = KIND_UP
                        self.legs[t] = 1
                        anchor = p1 if hi0 else p0
                        self.prot[t] = anchor
                        self.imp_orig[t] = anchor
                        self.imp_ext[t] = p0 if hi0 else p1
                        self.retr_conf[t] = math.nan
                        trans_mask |= t_bit
                        self.last_origin_p[t] = self.term_lo_p[t]
                        self.last_origin_b[t] = self.term_lo_b[t]
                        self.term_lo_p[t] = math.nan
                        self.term_lo_b[t] = None
                    elif rg == REG_DOWNTREND and kd != KIND_DOWN:
                        self.kind[t] = KIND_DOWN
                        self.legs[t] = 1
                        anchor = p0 if hi0 else p1
                        self.prot[t] = anchor
                        self.imp_orig[t] = anchor
                        self.imp_ext[t] = p1 if hi0 else p0
                        self.retr_conf[t] = math.nan
                        trans_mask |= t_bit
                        self.last_origin_p[t] = self.term_hi_p[t]
                        self.last_origin_b[t] = self.term_hi_b[t]
                        self.term_hi_p[t] = math.nan
                        self.term_hi_b[t] = None
                    elif kd == KIND_UP:
                        if hi0 and self.regime[t] == REG_UPTREND:
                            if self.leg_locked[t]:
                                self.imp_ext[t] = p0
                            else:
                                self.legs[t] += 1
                                self.imp_orig[t] = self.prot[t]
                                self.imp_ext[t] = p0
                        if not hi0:
                            den = self.imp_ext[t] - self.imp_orig[t]
                            if not math.isnan(den) and den > 0.0:
                                self.retr_conf[t] = (self.imp_ext[t] - p0) / den
                            if math.isnan(self.prot[t]) or p0 >= self.prot[t] - eq_piv:
                                self.prot[t] = p0
                            else:
                                self.kind[t] = KIND_NONE
                                death_mask |= t_bit
                    elif kd == KIND_DOWN:
                        if (not hi0) and self.regime[t] == REG_DOWNTREND:
                            if self.leg_locked[t]:
                                self.imp_ext[t] = p0
                            else:
                                self.legs[t] += 1
                                self.imp_orig[t] = self.prot[t]
                                self.imp_ext[t] = p0
                        if hi0:
                            den2 = self.imp_orig[t] - self.imp_ext[t]
                            if not math.isnan(den2) and den2 > 0.0:
                                self.retr_conf[t] = (p0 - self.imp_ext[t]) / den2
                            if math.isnan(self.prot[t]) or p0 <= self.prot[t] + eq_piv:
                                self.prot[t] = p0
                            else:
                                self.kind[t] = KIND_NONE
                                death_mask |= t_bit

                kd_f = self.kind[t]
                if kd_f == KIND_UP:
                    self.regime[t] = REG_UPTREND
                elif kd_f == KIND_DOWN:
                    self.regime[t] = REG_DOWNTREND

                if self.regime[t] != self.prev_regime[t]:
                    chg_mask |= t_bit
                    self.prev_regime[t] = self.regime[t]
                self.leg_locked[t] = False

        # 3) Developing-side early regime lock & derived reads
        for t in range(self.n_tiers):
            t_bit = 1 << t
            ev = sp.bit_get(dev_mask, t) or sp.bit_get(conf_mask, t) or sp.bit_get(death_mask, t)
            dd = pb.dir[t]

            if dd != 0 and (not self.leg_locked[t]) and pb.cnt[t] >= 3:
                eq_l = eq_tol if math.isnan(self.eq_band[t]) else self.eq_band[t]
                e0, _, _ = _pv(pb, t, 0)
                e1, _, _ = _pv(pb, t, 1)
                e2, _, _ = _pv(pb, t, 2)
                ex_p = pb.ext_p[t]
                kd_e = self.kind[t]
                rg_e = 0

                if dd == 1 and not math.isnan(ex_p) and ex_p > e1 + eq_l:
                    lo_d3 = 1 if e0 > e2 + eq_l else (-1 if e0 < e2 - eq_l else 0)
                    if lo_d3 == 0:
                        e4a, _, _ = _pv(pb, t, 4)
                        if not math.isnan(e4a) and e2 > e4a + eq_l:
                            lo_d3 = 1
                    rg_e = (
                        REG_UPTREND
                        if lo_d3 == 1
                        else (REG_EXPANDING if lo_d3 == -1 else (REG_UPTREND if kd_e == KIND_UP else REG_HH_EQL))
                    )
                if dd == -1 and not math.isnan(ex_p) and ex_p < e1 - eq_l:
                    hi_d3 = 1 if e0 > e2 + eq_l else (-1 if e0 < e2 - eq_l else 0)
                    if hi_d3 == 0:
                        e4b, _, _ = _pv(pb, t, 4)
                        if not math.isnan(e4b) and e2 < e4b - eq_l:
                            hi_d3 = -1
                    rg_e = (
                        REG_DOWNTREND
                        if hi_d3 == -1
                        else (REG_EXPANDING if hi_d3 == 1 else (REG_DOWNTREND if kd_e == KIND_DOWN else REG_EQH_LL))
                    )

                kd_l = self.kind[t]
                if kd_l == KIND_UP and rg_e != 0:
                    rg_e = REG_UPTREND
                if kd_l == KIND_DOWN and rg_e != 0:
                    rg_e = REG_DOWNTREND

                if rg_e != 0 and rg_e != self.regime[t]:
                    ev = True
                    self.regime[t] = rg_e
                    self.leg_locked[t] = True
                    if rg_e == REG_UPTREND and self.kind[t] != KIND_UP:
                        self.kind[t] = KIND_UP
                        self.legs[t] = 1
                        self.prot[t] = e0
                        self.imp_orig[t] = e0
                        self.imp_ext[t] = ex_p
                        self.retr_conf[t] = math.nan
                        trans_mask |= t_bit
                        self.last_origin_p[t] = self.term_lo_p[t]
                        self.last_origin_b[t] = self.term_lo_b[t]
                        self.term_lo_p[t] = math.nan
                        self.term_lo_b[t] = None
                    elif rg_e == REG_DOWNTREND and self.kind[t] != KIND_DOWN:
                        self.kind[t] = KIND_DOWN
                        self.legs[t] = 1
                        self.prot[t] = e0
                        self.imp_orig[t] = e0
                        self.imp_ext[t] = ex_p
                        self.retr_conf[t] = math.nan
                        trans_mask |= t_bit
                        self.last_origin_p[t] = self.term_hi_p[t]
                        self.last_origin_b[t] = self.term_hi_b[t]
                        self.term_hi_p[t] = math.nan
                        self.term_hi_b[t] = None
                    elif rg_e == REG_UPTREND and self.kind[t] == KIND_UP:
                        self.legs[t] += 1
                        self.imp_orig[t] = self.prot[t]
                        self.imp_ext[t] = ex_p
                    elif rg_e == REG_DOWNTREND and self.kind[t] == KIND_DOWN:
                        self.legs[t] += 1
                        self.imp_orig[t] = self.prot[t]
                        self.imp_ext[t] = ex_p

                    if not sp.bit_get(chg_mask, t):
                        chg_mask |= t_bit
                    self.prev_regime[t] = rg_e

            if not ev:
                continue

            kd2 = self.kind[t]
            if kd2 == KIND_NONE or dd == 0:
                self.phase[t] = PHASE_NONE
            elif (kd2 == KIND_UP and dd == 1) or (kd2 == KIND_DOWN and dd == -1):
                self.phase[t] = PHASE_IMPULSE
            else:
                self.phase[t] = PHASE_PULLBACK

            rl = math.nan
            ex_p2 = pb.ext_p[t]
            if kd2 == KIND_UP and dd == -1 and not math.isnan(ex_p2):
                den3 = self.imp_ext[t] - self.imp_orig[t]
                if not math.isnan(den3) and den3 > 0.0:
                    rl = (self.imp_ext[t] - ex_p2) / den3
            if kd2 == KIND_DOWN and dd == 1 and not math.isnan(ex_p2):
                den4 = self.imp_orig[t] - self.imp_ext[t]
                if not math.isnan(den4) and den4 > 0.0:
                    rl = (ex_p2 - self.imp_ext[t]) / den4
            self.retr_live[t] = rl

            dr = REG_UNDEFINED
            if dd != 0 and pb.cnt[t] >= 3 and not math.isnan(ex_p2):
                q0, _, _ = _pv(pb, t, 0)
                q1, _, _ = _pv(pb, t, 1)
                q2, _, _ = _pv(pb, t, 2)
                q3, _, _ = _pv(pb, t, 3)
                q4, _, _ = _pv(pb, t, 4)
                dev_is_hi = dd == 1
                h_a2 = ex_p2 if dev_is_hi else q0
                h_b2 = q1 if dev_is_hi else q2
                l_a2 = q0 if dev_is_hi else ex_p2
                l_b2 = q2 if dev_is_hi else q1
                h_c2 = q3 if dev_is_hi else q4
                l_c2 = q4 if dev_is_hi else q3
                eq_d = eq_tol if math.isnan(self.eq_band[t]) else self.eq_band[t]
                dr = _grid(h_a2, h_b2, l_a2, l_b2, dev_is_hi, eq_d, self.regime[t], self.kind[t], h_c2, l_c2)
                kd_d = self.kind[t]
                if kd_d == KIND_UP and dr != 0:
                    dr = REG_UPTREND
                if kd_d == KIND_DOWN and dr != 0:
                    dr = REG_DOWNTREND
            self.dev_reg[t] = dr

        return chg_mask, trans_mask, death_mask

    def struct_get(self, tier: int = 0) -> tuple[int, int, int, int, float, float, float, int]:
        """Return `(regime, kind, phase, legs, retr_live, retr_conf, prot, dev_reg)` for `tier`."""
        return (
            self.regime[tier],
            self.kind[tier],
            self.phase[tier],
            self.legs[tier],
            self.retr_live[tier],
            self.retr_conf[tier],
            self.prot[tier],
            self.dev_reg[tier],
        )

    def nest_text(self) -> str:
        """Multi-theta nesting readout matching `DCLadderStructV6.nestText`."""
        parts: list[str] = []
        for t in range(self.n_tiers):
            kd = self.kind[t]
            ph = self.phase[t]
            if kd == 0:
                piece = regime_name(self.regime[t])
            else:
                pref = "pullback in " if ph == 2 else ("impulse in " if ph == 1 else "")
                piece = pref + ("UP" if kd == 1 else "DOWN")
            parts.append(f"T{t} {piece}")
        return " ⊂ ".join(parts)


@dataclass
class SwingStructResult:
    n: int
    index: pd.Index
    pivots_result: sp.SwingPivotsResult
    regime: np.ndarray
    kind: np.ndarray
    phase: np.ndarray
    legs: np.ndarray
    prot: np.ndarray
    imp_orig: np.ndarray
    imp_ext: np.ndarray
    retr_conf: np.ndarray
    retr_live: np.ndarray
    dev_reg: np.ndarray
    leg_locked: np.ndarray
    genesis: np.ndarray
    death: np.ndarray
    regime_changed: np.ndarray

    @property
    def is_uptrend(self) -> bool:
        return self.n > 0 and int(self.kind[-1]) == KIND_UP

    @property
    def is_downtrend(self) -> bool:
        return self.n > 0 and int(self.kind[-1]) == KIND_DOWN

    @property
    def latest_regime(self) -> int:
        return int(self.regime[-1]) if self.n > 0 else REG_UNDEFINED

    @property
    def latest_regime_name(self) -> str:
        return regime_name(self.latest_regime)

    @property
    def latest_kind(self) -> int:
        return int(self.kind[-1]) if self.n > 0 else KIND_NONE

    @property
    def latest_phase(self) -> int:
        return int(self.phase[-1]) if self.n > 0 else PHASE_NONE

    @property
    def latest_phase_name(self) -> str:
        return phase_name(self.latest_phase)

    @property
    def latest_legs(self) -> int:
        return int(self.legs[-1]) if self.n > 0 else 0

    @property
    def latest_prot(self) -> float:
        return float(self.prot[-1]) if self.n > 0 else math.nan

    @property
    def latest_imp_orig(self) -> float:
        return float(self.imp_orig[-1]) if self.n > 0 else math.nan

    @property
    def latest_imp_ext(self) -> float:
        return float(self.imp_ext[-1]) if self.n > 0 else math.nan

    @property
    def latest_retr_live(self) -> float:
        return float(self.retr_live[-1]) if self.n > 0 else math.nan

    @property
    def latest_retr_conf(self) -> float:
        return float(self.retr_conf[-1]) if self.n > 0 else math.nan

    @property
    def latest_leg_locked(self) -> bool:
        return bool(self.leg_locked[-1]) if self.n > 0 else False


def detect_swing_structure(
    df: pd.DataFrame,
    theta: float | None = None,
    tf: str = "1D",
    atr_length: int = 14,
    eq_tol_atr: float = 0.1,
    eq_tol: float | np.ndarray | None = None,
    struct_confirm: bool = True,
    intrabar: bool = True,
    child_df: pd.DataFrame | None = None,
    hi_first: Sequence[int] | np.ndarray | None = None,
) -> SwingStructResult:
    """Run causal `DCLadderKernelV7` + `DCLadderStructV6` in a single pass."""
    eff_theta = float(sp.auto_theta(tf) if theta is None else theta)
    if df is None or len(df) == 0:
        empty_sp = sp.detect_swing_pivots(pd.DataFrame(), theta=eff_theta, tf=tf, atr_length=atr_length)
        return SwingStructResult(
            n=0,
            index=pd.Index([]) if df is None else df.index,
            pivots_result=empty_sp,
            regime=np.zeros(0, dtype=np.int8),
            kind=np.zeros(0, dtype=np.int8),
            phase=np.zeros(0, dtype=np.int8),
            legs=np.zeros(0, dtype=np.int64),
            prot=np.zeros(0, dtype=np.float64),
            imp_orig=np.zeros(0, dtype=np.float64),
            imp_ext=np.zeros(0, dtype=np.float64),
            retr_conf=np.zeros(0, dtype=np.float64),
            retr_live=np.zeros(0, dtype=np.float64),
            dev_reg=np.zeros(0, dtype=np.int8),
            leg_locked=np.zeros(0, dtype=bool),
            genesis=np.zeros(0, dtype=bool),
            death=np.zeros(0, dtype=bool),
            regime_changed=np.zeros(0, dtype=bool),
        )

    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    n = len(df)
    idx = df.index

    atr = sp.atr_wilder(h, l, c, length=atr_length)
    if eq_tol is None:
        eq_tol_arr = np.where(np.isnan(atr), 0.0, atr) * float(eq_tol_atr)
    elif np.ndim(eq_tol) == 0:
        eq_tol_arr = np.full(n, float(eq_tol), dtype=np.float64)
    else:
        eq_tol_arr = np.asarray(eq_tol, dtype=np.float64)
        if len(eq_tol_arr) != n:
            raise ValueError(f"eq_tol array length {len(eq_tol_arr)} != frame length {n}")

    if hi_first is not None:
        ord_arr = np.asarray(hi_first, dtype=np.int8)
        if len(ord_arr) != n:
            raise ValueError(f"hi_first length {len(ord_arr)} != frame length {n}")
    elif child_df is not None:
        ord_arr = sp.compute_intrabar_order(df, child_df)
    else:
        ord_arr = np.zeros(n, dtype=np.int8)

    pb = sp.PivotBook(n_tiers=1, cap_per_tier=None)
    sb = StructBook(n_tiers=1)

    dev_swing_dir = np.zeros(n, dtype=np.int8)
    dev_pivot_price = np.full(n, math.nan, dtype=np.float64)
    dev_pivot_bar = np.full(n, -1, dtype=np.int64)
    dev_pivot_body = np.full(n, math.nan, dtype=np.float64)
    dev_extended = np.zeros(n, dtype=bool)
    pivot_confirmed = np.zeros(n, dtype=np.int8)
    confirmed_pivot_idx = np.full(n, -1, dtype=np.int64)
    last_confirmed_idx = np.full(n, -1, dtype=np.int64)
    confirmed_pivots: list[sp.ConfirmedPivot] = []

    regime_arr = np.zeros(n, dtype=np.int8)
    kind_arr = np.zeros(n, dtype=np.int8)
    phase_arr = np.zeros(n, dtype=np.int8)
    legs_arr = np.zeros(n, dtype=np.int64)
    prot_arr = np.full(n, math.nan, dtype=np.float64)
    imp_orig_arr = np.full(n, math.nan, dtype=np.float64)
    imp_ext_arr = np.full(n, math.nan, dtype=np.float64)
    retr_conf_arr = np.full(n, math.nan, dtype=np.float64)
    retr_live_arr = np.full(n, math.nan, dtype=np.float64)
    dev_reg_arr = np.zeros(n, dtype=np.int8)
    leg_locked_arr = np.zeros(n, dtype=bool)
    genesis_arr = np.zeros(n, dtype=bool)
    death_arr = np.zeros(n, dtype=bool)
    chg_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        prev_h = float(h[i - 1]) if i > 0 else None
        prev_l = float(l[i - 1]) if i > 0 else None
        eq_t = float(eq_tol_arr[i])
        atr_v = float(atr[i])

        conf_mask, dev_mask = pb.pivot_tick(
            bar_index=i,
            open_=float(o[i]),
            high=float(h[i]),
            low=float(l[i]),
            close=float(c[i]),
            prev_high=prev_h,
            prev_low=prev_l,
            theta0_atr=eff_theta,
            atr=atr_v,
            eq_tol=eq_t,
            struct_confirm=struct_confirm,
            intrabar=intrabar,
            tier_mul=(1.0,),
            hi_first=int(ord_arr[i]),
        )

        if sp.bit_get(conf_mask, 0):
            m0 = pb.pivot_at(0, 0)
            if m0 is not None:
                p0, b0, cb0, hi0, tg0, bd0 = m0
                piv_idx_new = len(confirmed_pivots)
                confirmed_pivots.append(
                    sp.ConfirmedPivot(
                        bar=b0,
                        conf_bar=cb0,
                        price=p0,
                        is_high=hi0,
                        tag=sp.tag_name(tg0),
                        tag_code=tg0,
                        body=bd0,
                        time=idx[b0],
                        conf_time=idx[cb0],
                    )
                )
                pivot_confirmed[i] = 1 if hi0 else -1
                confirmed_pivot_idx[i] = piv_idx_new

        dev_d, dev_ep, dev_eb, dev_ebody = pb.dev_pivot(0)
        dev_swing_dir[i] = dev_d
        dev_pivot_price[i] = dev_ep
        dev_pivot_bar[i] = -1 if dev_eb is None else int(dev_eb)
        dev_pivot_body[i] = dev_ebody
        dev_extended[i] = sp.bit_get(dev_mask, 0)
        last_confirmed_idx[i] = len(confirmed_pivots) - 1

        chg_mask, trans_mask, death_mask = sb.struct_tick(
            pb=pb,
            high=float(h[i]),
            low=float(l[i]),
            close=float(c[i]),
            conf_mask=conf_mask,
            dev_mask=dev_mask,
            eq_tol=eq_t,
            intrabar=intrabar,
        )

        regime_arr[i] = sb.regime[0]
        kind_arr[i] = sb.kind[0]
        phase_arr[i] = sb.phase[0]
        legs_arr[i] = sb.legs[0]
        prot_arr[i] = sb.prot[0]
        imp_orig_arr[i] = sb.imp_orig[0]
        imp_ext_arr[i] = sb.imp_ext[0]
        retr_conf_arr[i] = sb.retr_conf[0]
        retr_live_arr[i] = sb.retr_live[0]
        dev_reg_arr[i] = sb.dev_reg[0]
        leg_locked_arr[i] = sb.leg_locked[0]
        genesis_arr[i] = sp.bit_get(trans_mask, 0)
        death_arr[i] = sp.bit_get(death_mask, 0)
        chg_arr[i] = sp.bit_get(chg_mask, 0)

    sp_res = sp.SwingPivotsResult(
        n=n,
        index=idx,
        theta=eff_theta,
        tf=str(tf),
        atr=atr,
        eq_tol=eq_tol_arr,
        hi_first_used=ord_arr,
        confirmed_pivots=confirmed_pivots,
        confirmed_swings=[],
        developing_swing=None,
        sideways_swings=[],
        live_sideways_swing=None,
        dev_swing_dir=dev_swing_dir,
        dev_pivot_price=dev_pivot_price,
        dev_pivot_bar=dev_pivot_bar,
        dev_pivot_body=dev_pivot_body,
        dev_extended=dev_extended,
        pivot_confirmed=pivot_confirmed,
        confirmed_pivot_idx=confirmed_pivot_idx,
        last_confirmed_idx=last_confirmed_idx,
    )

    return SwingStructResult(
        n=n,
        index=idx,
        pivots_result=sp_res,
        regime=regime_arr,
        kind=kind_arr,
        phase=phase_arr,
        legs=legs_arr,
        prot=prot_arr,
        imp_orig=imp_orig_arr,
        imp_ext=imp_ext_arr,
        retr_conf=retr_conf_arr,
        retr_live=retr_live_arr,
        dev_reg=dev_reg_arr,
        leg_locked=leg_locked_arr,
        genesis=genesis_arr,
        death=death_arr,
        regime_changed=chg_arr,
    )


def detect_uptrend_setup(
    df: pd.DataFrame,
    lookback_bars: int | None = 360,
    theta: float | None = None,
    tf: str = "1D",
    atr_length: int = 14,
    eq_tol_atr: float = 0.1,
    struct_confirm: bool = True,
    intrabar: bool = True,
) -> tuple[dict[str, Any] | None, SwingStructResult]:
    """Detect whether `df`'s current bar is in a DCLadderStructV6 Uptrend."""
    work = df.tail(lookback_bars) if (lookback_bars is not None and df is not None and len(df) > lookback_bars) else df
    res = detect_swing_structure(
        work,
        theta=theta,
        tf=tf,
        atr_length=atr_length,
        eq_tol_atr=eq_tol_atr,
        struct_confirm=struct_confirm,
        intrabar=intrabar,
    )
    if not res.is_uptrend:
        return None, res

    n = res.n
    start_bar = n - 1
    while start_bar > 0 and int(res.kind[start_bar - 1]) == KIND_UP:
        start_bar -= 1

    closes = work["close"].to_numpy(dtype=np.float64)
    c_start = float(closes[start_bar])
    c_end = float(closes[-1])
    uptrend_bars = (n - 1) - start_bar + 1
    uptrend_net_pct = ((c_end / c_start) - 1.0) * 100.0 if c_start > 0.0 else 0.0

    ph = res.latest_phase
    state = "pullback" if ph == PHASE_PULLBACK else "impulse"
    early_lock = res.latest_leg_locked
    if early_lock and res.latest_legs == 1 and state == "impulse":
        status = "Early Up"
    elif state == "impulse":
        status = "Impulse"
    else:
        status = "Pullback"

    imp_ext = res.latest_imp_ext
    prot = res.latest_prot
    trigger = float(work["high"].iloc[-1]) if math.isnan(imp_ext) else imp_ext
    level = float(work["low"].iloc[-1]) if math.isnan(prot) else prot

    rl = res.latest_retr_live
    rc = res.latest_retr_conf

    payload: dict[str, Any] = {
        "setup": "uptrend",
        "state": state,
        "status": status,
        "trigger": round(trigger, 4),
        "level": round(level, 4),
        "legs": res.latest_legs,
        "phase": ph,
        "phase_name": phase_name(ph),
        "early_lock": early_lock,
        "bars": int(uptrend_bars),
        "net_pct": round(uptrend_net_pct, 1),
        "retr_live_pct": round(rl * 100.0, 1) if not math.isnan(rl) else None,
        "retr_conf_pct": round(rc * 100.0, 1) if not math.isnan(rc) else None,
        "uptrend_from": str(work.index[start_bar])[:10],
        "uptrend_to": str(work.index[-1])[:10],
        "regime": "UPTREND",
        "pattern": "HH+HL (Early)" if early_lock else "HH+HL",
    }
    return payload, res


def build_prev_uptrend_candidate(
    df: pd.DataFrame,
    struct_res: SwingStructResult,
    uc_state: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Build candidate metadata when bar -2 was in DCLadderStructV6 Uptrend."""
    if df is None or struct_res is None or struct_res.n < 2 or not uc_state:
        return None
    if not bool(uc_state.get("uc_has_pivot_low", False)):
        return None
    n = struct_res.n
    if int(struct_res.kind[n - 2]) != KIND_UP:
        return None

    work = df.tail(n) if len(df) != n else df
    start_bar = n - 2
    while start_bar > 0 and int(struct_res.kind[start_bar - 1]) == KIND_UP:
        start_bar -= 1

    closes = work["close"].to_numpy(dtype=np.float64)
    c_start = float(closes[start_bar])
    c_today = float(closes[n - 1])
    low_today = float(work["low"].iloc[-1])
    uptrend_bars = (n - 2) - start_bar + 1
    uptrend_net_pct = ((c_today / c_start) - 1.0) * 100.0 if c_start > 0.0 else 0.0

    piv_low_raw = uc_state.get("uc_pivot_low_price")
    piv_low = float(piv_low_raw) if piv_low_raw is not None else math.nan
    prev_prot = float(struct_res.prot[n - 2])
    prev_imp_ext = float(struct_res.imp_ext[n - 2])
    trigger = float(work["high"].iloc[n - 2]) if math.isnan(prev_imp_ext) else prev_imp_ext
    level = prev_prot if math.isnan(piv_low) else piv_low

    uptrend_broken_today = int(struct_res.kind[n - 1]) != KIND_UP
    reclaimed_today = (not math.isnan(piv_low)) and (c_today >= piv_low)
    state = "reclaim" if reclaimed_today else "below"
    status = "UC Reclaim" if reclaimed_today else "UC Below"

    rl = float(struct_res.retr_live[n - 2])
    rc = float(struct_res.retr_conf[n - 2])
    ph = int(struct_res.phase[n - 2])
    early_lock = bool(struct_res.leg_locked[n - 2])
    piv_tag = str(uc_state.get("uc_pivot_low_tag") or "PL")

    return {
        "setup": "undercut_uptrend",
        "state": state,
        "status": status,
        "trigger": round(trigger, 4),
        "level": round(level, 4),
        "today_low": round(low_today, 4),
        "uptrend_broken_today": bool(uptrend_broken_today),
        "today_kind": int(struct_res.kind[n - 1]),
        "prev_kind": int(struct_res.kind[n - 2]),
        "legs": int(struct_res.legs[n - 2]),
        "phase": ph,
        "phase_name": phase_name(ph),
        "early_lock": early_lock,
        "bars": int(uptrend_bars),
        "net_pct": round(uptrend_net_pct, 1),
        "retr_live_pct": round(rl * 100.0, 1) if not math.isnan(rl) else None,
        "retr_conf_pct": round(rc * 100.0, 1) if not math.isnan(rc) else None,
        "uptrend_from": str(work.index[start_bar])[:10],
        "uptrend_to": str(work.index[n - 2])[:10],
        "regime": "BROKEN_UP" if uptrend_broken_today else "UPTREND",
        "pattern": f"Prev Up{' (Broken)' if uptrend_broken_today else ''} · UC {piv_tag}",
    }


def detect_undercut_uptrend_setup(
    df: pd.DataFrame,
    threshold_atr: float = 0.0,
    lookback_bars: int | None = 360,
    theta: float | None = None,
    tf: str = "1D",
    atr_length: int = 14,
    eq_tol_atr: float = 0.1,
    struct_confirm: bool = True,
    intrabar: bool = True,
) -> tuple[dict[str, Any] | None, SwingStructResult, dict[str, Any]]:
    """Detect tickers in DCLadderStructV6 Uptrend yesterday with first Pivot Low undercut today."""
    work = df.tail(lookback_bars) if (lookback_bars is not None and df is not None and len(df) > lookback_bars) else df
    res = detect_swing_structure(
        work,
        theta=theta,
        tf=tf,
        atr_length=atr_length,
        eq_tol_atr=eq_tol_atr,
        struct_confirm=struct_confirm,
        intrabar=intrabar,
    )
    uc_state = undercut_detectors.compute_latest_state_from_pivots(work, res.pivots_result)
    cand = build_prev_uptrend_candidate(work, res, uc_state)
    if cand is None:
        return None, res, uc_state
    is_uc = undercut_detectors.is_first_undercut_at_threshold(
        uc_state.get("uc_cur_depth_atr"),
        uc_state.get("uc_prev_max_depth_atr"),
        threshold_atr=threshold_atr,
        has_pivot_low=bool(uc_state.get("uc_has_pivot_low", False)),
    )
    if not is_uc:
        return None, res, uc_state
    payload: dict[str, Any] = {
        **cand,
        **uc_state,
        "uc_is_undercut": True,
    }
    return payload, res, uc_state
