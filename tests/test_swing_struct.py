#!/usr/bin/env python3
"""tests/test_swing_struct.py — Unit & parity tests for swing_struct.py (DCLadderStructV6)."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

import swing_pivots as sp
import swing_struct as st


def _make_ohlcv(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    start: str = "2026-01-02",
) -> pd.DataFrame:
    n = len(closes)
    idx = pd.date_range(start, periods=n, freq="B")
    return pd.DataFrame(
        {
            "open": np.asarray(opens, dtype=float),
            "high": np.asarray(highs, dtype=float),
            "low": np.asarray(lows, dtype=float),
            "close": np.asarray(closes, dtype=float),
            "volume": np.full(n, 1_000_000.0, dtype=float),
        },
        index=idx,
    )


def _make_synthetic_wave_df(n: int = 220, seed: int = 88) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-02", periods=n, freq="B")
    o = np.empty(n, dtype=float)
    h = np.empty(n, dtype=float)
    l = np.empty(n, dtype=float)
    c = np.empty(n, dtype=float)

    px = 100.0
    for i in range(n):
        wave = 0.018 * math.sin(i / 6.0) + 0.002 + rng.normal(0.0, 0.015)
        o_i = px
        c_i = max(5.0, px * math.exp(wave))
        wick_up = abs(rng.normal(0.0, 0.007)) * max(o_i, c_i)
        wick_dn = abs(rng.normal(0.0, 0.007)) * min(o_i, c_i)
        h_i = max(o_i, c_i) + wick_up
        l_i = max(1.0, min(o_i, c_i) - wick_dn)
        o[i], h[i], l[i], c[i] = o_i, h_i, l_i, c_i
        px = c_i

    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 1_000_000.0)},
        index=idx,
    )


class TestSwingStruct(unittest.TestCase):
    def _build_uptrend_with_early_lock_df(self) -> pd.DataFrame:
        # Sequence engineered with atr_length=3, theta=1.0, eq_tol=0.10:
        # 0..2: flat [9.5, 10.5] -> ATR[2]=1.0
        # 3: high=12.0 -> confirms L at 9.5 (bar 2), DIR_UP
        # 4: high=13.0, low=12.2 -> extends H to 13.0
        # 5: low=10.6 -> confirms H at 13.0 (bar 4), DIR_DOWN
        # 6: high=12.5, low=11.0 -> confirms HL at 10.6 (bar 5), DIR_UP (cnt=3: L=9.5, H=13.0, HL=10.6)
        # 7: high=13.5, low=12.3 -> developing extreme 13.5 > 13.0 + 0.10 -> EARLY LOCK UPTREND!
        # 8: low=11.5 -> confirms HH at 13.5 (bar 7), leg_locked reconciles legs=1 (NOT 2!)
        return _make_ohlcv(
            opens=[10.0, 10.0, 10.0, 10.6, 12.2, 12.8, 10.8, 12.4, 13.2],
            highs=[10.5, 10.5, 10.5, 12.0, 13.0, 12.9, 12.5, 13.5, 13.3],
            lows=[9.5, 9.5, 9.5, 10.6, 12.2, 10.6, 11.0, 12.3, 11.5],
            closes=[10.0, 10.0, 10.0, 11.8, 12.9, 10.8, 12.3, 13.3, 11.6],
        )

    def test_early_lock_via_developing_high_and_reconciliation(self):
        """Developing candle's high > lastHigh + eqTol triggers UPTREND early lock with 3 pivots."""
        df = self._build_uptrend_with_early_lock_df()
        res = st.detect_swing_structure(df, theta=1.0, atr_length=3, eq_tol=0.10)

        # At bar 6: 3 confirmed pivots (L=9.5, H=13.0, HL=10.6), developing high=12.5 <= 13.1 -> not uptrend yet
        self.assertEqual(res.kind[6], st.KIND_NONE)
        self.assertFalse(res.leg_locked[6])

        # At bar 7: developing high reaches 13.5 > 13.0 + 0.10 -> early lock UPTREND!
        self.assertEqual(res.kind[7], st.KIND_UP)
        self.assertEqual(res.regime[7], st.REG_UPTREND)
        self.assertTrue(res.leg_locked[7])
        self.assertTrue(res.genesis[7])
        self.assertEqual(res.legs[7], 1)
        self.assertAlmostEqual(res.prot[7], 10.6)
        self.assertEqual(res.phase[7], st.PHASE_IMPULSE)

        # At bar 8: HH at 13.5 confirms, leg_locked clears, legs stays 1 (no double-count), phase=Pullback
        self.assertEqual(res.kind[8], st.KIND_UP)
        self.assertEqual(res.regime[8], st.REG_UPTREND)
        self.assertFalse(res.leg_locked[8])
        self.assertEqual(res.legs[8], 1)
        self.assertAlmostEqual(res.imp_ext[8], 13.5)
        self.assertEqual(res.phase[8], st.PHASE_PULLBACK)
        self.assertGreater(res.retr_live[8], 0.0)

    def test_equal_band_death_check_and_detect_uptrend_setup(self):
        """Equal low within prot - eqL keeps uptrend alive; breach below prot - eqL kills it."""
        df = self._build_uptrend_with_early_lock_df()
        # Append bar 9 holding within prot - eqL (10.6 - 0.10 = 10.50 -> low=10.55)
        df_hold = _make_ohlcv(
            opens=df["open"].tolist() + [11.6],
            highs=df["high"].tolist() + [11.7],
            lows=df["low"].tolist() + [10.55],
            closes=df["close"].tolist() + [10.9],
        )
        up_hold, res_hold = st.detect_uptrend_setup(df_hold, theta=1.0, atr_length=3, eq_tol_atr=0.10)
        # Re-run with fixed eq_tol=0.10 to verify equal-band survival
        res_eq = st.detect_swing_structure(df_hold, theta=1.0, atr_length=3, eq_tol=0.10)
        self.assertEqual(res_eq.kind[-1], st.KIND_UP)
        self.assertFalse(res_eq.death[-1])
        self.assertIsNotNone(up_hold)
        self.assertEqual(res_hold.kind[-1], st.KIND_UP)

        # Now breach below prot - eqL (low = 10.10 < 10.50) -> kills uptrend
        df_dead = _make_ohlcv(
            opens=df["open"].tolist() + [11.6],
            highs=df["high"].tolist() + [11.7],
            lows=df["low"].tolist() + [10.10],
            closes=df["close"].tolist() + [10.2],
        )
        res_dead = st.detect_swing_structure(df_dead, theta=1.0, atr_length=3, eq_tol=0.10)
        self.assertEqual(res_dead.kind[-1], st.KIND_NONE)
        self.assertTrue(res_dead.death[-1])

        up_dead, _ = st.detect_uptrend_setup(df_dead, theta=1.0, atr_length=3, eq_tol_atr=0.05)
        self.assertIsNone(up_dead)

    def test_grid_general_rule_and_eq_inheritance(self):
        """Verify f_grid EQ inheritance and StructBook alive-trend override."""
        # EQ inheritance: EQL (lA == lB within eq_tol) whose previous low lB > lC + eq_tol (HL) -> loD=1 -> UPTREND!
        rg = st._grid(
            h_a=12.0, h_b=11.0,  # HH
            l_a=10.0, l_b=10.0,  # EQL
            newest_is_hi=True, eq_tol=0.1, prev_regime=0, kind=0,
            h_c=10.5, l_c=9.0,   # prior low lB=10.0 > lC=9.0 + 0.1 -> HL!
        )
        self.assertEqual(rg, st.REG_UPTREND)

        # Without lB > lC + eq_tol, HH+EQL with kind=0 stays REG_HH_EQL (8), while kind=1 keeps REG_UPTREND (1)
        self.assertEqual(st._grid(12.0, 11.0, 10.0, 10.0, True, 0.1, 0, 0, 10.5, 10.5), st.REG_HH_EQL)
        self.assertEqual(st._grid(12.0, 11.0, 10.0, 10.0, True, 0.1, 1, 1, 10.5, 10.5), st.REG_UPTREND)

        # General alive-trend rule: while kind==1, a confirmed LH followed by HL (normally CONTRACTING=3)
        # keeps regime == REG_UPTREND when kind==1 remains alive
        pb = sp.PivotBook(n_tiers=1)
        sb = st.StructBook(n_tiers=1)
        # Manually push L=9, H=12, HL=10, HH=14 -> uptrend genesis
        for pp, b, hi in [(9.0, 1, False), (12.0, 2, True), (10.0, 3, False), (14.0, 4, True)]:
            pb._push(0, pp, b, b + 1, hi, pp, 0.1)
            pb.dir[0] = 1 if not hi else -1
            pb.ext_p[0] = pp
            sb.struct_tick(pb, pp, pp, pp, 1, 0, 0.1, intrabar=True)
        self.assertEqual(sb.kind[0], st.KIND_UP)
        self.assertEqual(sb.regime[0], st.REG_UPTREND)
        # Now push LH=13.0 and HL=11.0 -> contracting pivots inside living uptrend
        pb._push(0, 11.0, 5, 6, False, 11.0, 0.1)
        pb.dir[0] = 1
        pb.ext_p[0] = 11.5
        sb.struct_tick(pb, 11.5, 11.0, 11.4, 1, 0, 0.1, intrabar=True)
        pb._push(0, 13.0, 7, 8, True, 13.0, 0.1)
        pb.dir[0] = -1
        pb.ext_p[0] = 12.5
        sb.struct_tick(pb, 13.0, 12.5, 12.6, 1, 0, 0.1, intrabar=True)
        self.assertEqual(sb.kind[0], st.KIND_UP)
        self.assertEqual(sb.regime[0], st.REG_UPTREND)

    def test_zero_lookahead_causality(self):
        """Truncating at any bar t matches full run's regime/kind/phase/legs/prot at t."""
        df = _make_synthetic_wave_df(n=200, seed=42)
        full = st.detect_swing_structure(df, tf="1D")
        for t in (20, 45, 75, 100, 135, 170, 199):
            trunc = st.detect_swing_structure(df.iloc[: t + 1].copy(), tf="1D")
            self.assertEqual(int(trunc.regime[-1]), int(full.regime[t]), f"Regime mismatch at t={t}")
            self.assertEqual(int(trunc.kind[-1]), int(full.kind[t]), f"Kind mismatch at t={t}")
            self.assertEqual(int(trunc.phase[-1]), int(full.phase[t]), f"Phase mismatch at t={t}")
            self.assertEqual(int(trunc.legs[-1]), int(full.legs[t]), f"Legs mismatch at t={t}")
            self.assertEqual(bool(trunc.leg_locked[-1]), bool(full.leg_locked[t]), f"Lock mismatch at t={t}")

    def test_undercut_uptrend_detects_when_positive_threshold_invalidates_uptrend(self):
        """When bar T-1 is KIND_UP and bar T undercuts prot HL (killing kind[T]), Undercut Uptrend catches it once."""
        base = self._build_uptrend_with_early_lock_df()

        # Append bar 9: low=10.10 breaches confirmed prot HL=10.6 -> kills uptrend on bar 9,
        # close=11.1 reclaims above 10.6 -> "reclaim" state.
        bar_reclaim = _make_ohlcv([11.6], [11.7], [10.10], [11.10], start=str((base.index[-1] + pd.offsets.BDay(1)).date()))
        df_reclaim = pd.concat([base, bar_reclaim])
        up_p, up_res = st.detect_uptrend_setup(df_reclaim, lookback_bars=None, theta=1.0, atr_length=3, eq_tol_atr=0.1)
        self.assertIsNone(up_p, "Uptrend setup must be invalidated once low breaches prot - eq_tol")
        self.assertEqual(int(up_res.kind[-2]), st.KIND_UP)
        self.assertEqual(int(up_res.kind[-1]), st.KIND_NONE)

        uc_p, _, uc_st = st.detect_undercut_uptrend_setup(
            df_reclaim, threshold_atr=0.25, lookback_bars=None, theta=1.0, atr_length=3, eq_tol_atr=0.1
        )
        self.assertIsNotNone(uc_p)
        self.assertEqual(uc_p["setup"], "undercut_uptrend")
        self.assertEqual(uc_p["state"], "reclaim")
        self.assertEqual(uc_p["status"], "UC Reclaim")
        self.assertTrue(uc_p["uptrend_broken_today"])
        self.assertAlmostEqual(float(uc_st["uc_pivot_low_price"]), 10.6, places=4)
        self.assertGreater(float(uc_st["uc_cur_depth_atr"]), 0.25)

        # If bar 9 instead closes below pivot low (10.2 < 10.6) -> state == "below"
        bar_below = _make_ohlcv([11.6], [11.7], [10.10], [10.20], start=str((base.index[-1] + pd.offsets.BDay(1)).date()))
        df_below = pd.concat([base, bar_below])
        uc_below, _, _ = st.detect_undercut_uptrend_setup(
            df_below, threshold_atr=0.25, lookback_bars=None, theta=1.0, atr_length=3, eq_tol_atr=0.1
        )
        self.assertIsNotNone(uc_below)
        self.assertEqual(uc_below["state"], "below")
        self.assertEqual(uc_below["status"], "UC Below")
        self.assertTrue(uc_below["uptrend_broken_today"])

        # A second bar after bar 9 was NOT in KIND_UP yesterday -> returns None
        bar_next = _make_ohlcv([10.3], [10.5], [9.9], [10.4], start=str((df_below.index[-1] + pd.offsets.BDay(1)).date()))
        df_next = pd.concat([df_below, bar_next])
        uc_next, _, _ = st.detect_undercut_uptrend_setup(
            df_next, threshold_atr=0.0, lookback_bars=None, theta=1.0, atr_length=3, eq_tol_atr=0.1
        )
        self.assertIsNone(uc_next)


if __name__ == "__main__":
    unittest.main()
