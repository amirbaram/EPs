#!/usr/bin/env python3
"""tests/test_drendel_gaps.py — Unit & causality tests for Drendel Gaps and Support Gap Undercut."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

import drendel_gaps as dg


def _make_ohlcv(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    start: str = "2026-06-01",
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


def _make_synthetic_wave_df(n: int = 240, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-02", periods=n, freq="B")
    o = np.empty(n, dtype=float)
    h = np.empty(n, dtype=float)
    l = np.empty(n, dtype=float)
    c = np.empty(n, dtype=float)
    px = 50.0
    for i in range(n):
        gap = rng.normal(0.0, 0.012) if (i % 7 == 0) else rng.normal(0.0, 0.003)
        o_i = max(2.0, px * math.exp(gap))
        ret = 0.006 * math.sin(i / 8.0) + rng.normal(0.0, 0.012)
        c_i = max(2.0, o_i * math.exp(ret))
        wick_up = abs(rng.normal(0.0, 0.006)) * max(o_i, c_i)
        wick_dn = abs(rng.normal(0.0, 0.006)) * min(o_i, c_i)
        h_i = max(o_i, c_i) + wick_up
        l_i = max(1.0, min(o_i, c_i) - wick_dn)
        o[i], h[i], l[i], c[i] = o_i, h_i, l_i, c_i
        px = c_i
    return pd.DataFrame(
        {"open": o, "high": h, "low": l, "close": c, "volume": np.full(n, 1_000_000.0)},
        index=idx,
    )


class TestDrendelGaps(unittest.TestCase):
    def test_rules_a_b_c_d_gap_up_and_gap_down_lifecycle(self):
        """Verify Creation, Intraday Transition, Close-Only Shrinking (never wicks), and Deletion."""
        # Bar 0: close=10.0
        # Bar 1: Gap Up (low=11.0 > 10.0) -> [10.0, 11.0], state="untested"
        # Bar 2: Non-gap overlapping (low=11.2, high=12.0, close=11.5) -> untouched
        # Bar 3: Untested -> Support (low=10.5 <= 11.0, close=11.2 > 11.0). Wick did NOT shrink top!
        # Bar 4: Close inside gap (low=10.4, close=10.6) -> shrunk top=10.6, state="support"
        # Bar 5: Deep wick below 10.6 (low=10.1, close=10.8) -> top stays 10.6 (wick never shrinks!)
        # Bar 6: Close <= bottom (close=9.9 <= 10.0) -> Gap Up deleted
        df_up = _make_ohlcv(
            opens=[9.8, 11.2, 11.4, 11.4, 10.9, 10.7, 10.5],
            highs=[10.2, 11.8, 12.0, 11.6, 11.3, 11.0, 10.9],
            lows=[9.6, 11.0, 11.2, 10.5, 10.4, 10.1, 9.8],
            closes=[10.0, 11.6, 11.5, 11.2, 10.6, 10.8, 9.9],
        )
        for cut, exp_state, exp_top, exp_shrunk, exp_active in [
            (2, "untested", 11.0, False, True),
            (3, "untested", 11.0, False, True),
            (4, "support", 11.0, False, True),
            (5, "support", 10.6, True, True),
            (6, "support", 10.6, True, True),
            (7, "support", 10.6, True, False),
        ]:
            gr = dg.detect_drendel_gaps(df_up.iloc[:cut])
            self.assertEqual(len(gr.all_gaps), 1)
            g = gr.all_gaps[0]
            self.assertEqual(g.direction, "up")
            self.assertAlmostEqual(g.bottom, 10.0)
            self.assertAlmostEqual(g.orig_top, 11.0)
            self.assertEqual(g.state, exp_state, f"cut={cut}")
            self.assertAlmostEqual(g.top, exp_top, msg=f"cut={cut}")
            self.assertEqual(g.shrunk, exp_shrunk, f"cut={cut}")
            self.assertEqual(g.active, exp_active, f"cut={cut}")

        # Gap Down lifecycle:
        # Bar 0: close=20.0
        # Bar 1: Gap Down (high=19.0 < 20.0, close=18.5) -> [19.0, 20.0], state="untested"
        # Bar 2: Untested -> Resistance (high=19.5 >= 19.0, close=18.8 < 19.0) -> wick didn't raise bottom
        # Bar 3: Close inside gap (close=19.4) -> bottom raises to 19.4
        # Bar 4: Close >= 20.0 -> deleted
        df_dn = _make_ohlcv(
            opens=[20.2, 18.8, 18.6, 18.9, 19.6],
            highs=[20.5, 19.0, 19.5, 19.6, 20.2],
            lows=[19.8, 18.4, 18.5, 18.8, 19.5],
            closes=[20.0, 18.5, 18.8, 19.4, 20.1],
        )
        g_mid = dg.detect_drendel_gaps(df_dn.iloc[:4]).all_gaps[0]
        self.assertEqual(g_mid.direction, "down")
        self.assertEqual(g_mid.state, "resistance")
        self.assertAlmostEqual(g_mid.top, 20.0)
        self.assertAlmostEqual(g_mid.bottom, 19.4)
        self.assertTrue(g_mid.active)

        g_del = dg.detect_drendel_gaps(df_dn).all_gaps[0]
        self.assertFalse(g_del.active)

    def test_support_gap_undercut_requires_close_above_to_arm_and_rearm(self):
        """Verify Support Gap undercut triggers only from above and requires close > top to re-arm."""
        # Bars 0..2: flat [9.5, 10.5], close=10.0 (ATR=1.0 cleanly)
        # Bar 3 (Day 2): Gap Up [10.0, 11.0], close=11.8
        # Bar 4: First test of untested gap -> low=10.8, close=11.4 -> untested->support! (arms for bar 5 since close=11.4 > 11.0)
        # Bar 5: Enters Support Gap from above (low=10.7, close=10.7 -> inside!) => TRIGGERS Support Gap Undercut!
        #        Gap shrinks to top=10.7, close <= 10.7 -> disarms (armed_support=False).
        # Bar 6: Dips to low=10.4 (< 10.7), close=11.2 (> 10.7) -> MUST NOT trigger because it did NOT enter from above;
        #        closing at 11.2 > 10.7 RE-ARMS it for bar 7!
        # Bar 7: Enters Support Gap [10.0, 10.7] from above (low=10.5, close=11.0) => TRIGGERS Support Gap Undercut again!
        # Bar 8: Immediately dips again on bar 8? On bar 7 close=11.0 > 10.7, wait: triggered on bar 7, so bar 8 must NOT re-trigger
        #        until a clean close > 10.7 bar occurs!
        o = [10.0, 10.0, 10.0, 11.2, 11.6, 11.2, 10.6, 11.1, 10.9, 11.3, 11.2]
        h = [10.5, 10.5, 10.5, 12.0, 11.9, 11.4, 11.3, 11.3, 11.2, 11.5, 11.4]
        l = [9.5, 9.5, 9.5, 11.0, 10.8, 10.7, 10.4, 10.5, 10.5, 11.1, 10.4]
        c = [10.0, 10.0, 10.0, 11.8, 11.4, 10.7, 11.2, 11.0, 11.1, 11.4, 10.9]
        df = _make_ohlcv(o, h, l, c)

        # Bar 5 triggered (reclaim=False, inside), bar 6 skipped (was disarmed), bar 7 triggered (reclaim),
        # bar 8 suppressed (no clean close > 10.7 between bar 7 trigger and bar 8), bar 9 clean close > 10.7 re-arms, bar 10 triggers!
        res = dg.detect_gap_undercuts(df, threshold_atr=0.0, include_untested=False, atr_length=3)
        self.assertEqual([e.bar for e in res.events], [5, 7, 10])
        self.assertEqual(res.events[0].close_posture, "inside")
        self.assertEqual(res.events[1].close_posture, "reclaim")
        self.assertEqual(res.events[2].close_posture, "reclaim")

        # include_untested=True also emits bar 4's untested first test
        res_inc = dg.detect_gap_undercuts(df, threshold_atr=0.0, include_untested=True, atr_length=3)
        self.assertEqual([(e.bar, e.prev_gap_state) for e in res_inc.events], [(4, "untested"), (5, "support"), (7, "support"), (10, "support")])

        # Zero-threshold bar 5 exact touch (low=10.7 == top=11.0 -> depth=+0.3 ATR). At thr=+0.5, bar 5 shouldn't trigger!
        res_pos = dg.detect_gap_undercuts(df, threshold_atr=0.5, include_untested=False, atr_length=3)
        self.assertNotIn(5, [e.bar for e in res_pos.events])

    def test_snapshot_state_equivalence_and_causality(self):
        """Exact zero-lookahead causality and bit-for-bit replay equivalence across +/-/0 thresholds."""
        df_wave = _make_synthetic_wave_df(n=240, seed=123)
        thresholds = [-0.25, 0.0, 0.25]
        for inc_unt, scope in [(False, "support"), (True, "all")]:
            full_by_thr = {
                thr: dg.detect_gap_undercuts(df_wave, threshold_atr=thr, include_untested=inc_unt, lookback_bars=None)
                for thr in thresholds
            }
            for t in (40, 85, 130, 175, 210, 239):
                prefix = df_wave.iloc[: t + 1].copy()
                st_t = dg.compute_latest_gap_undercut_state(prefix, lookback_bars=None)
                for thr in thresholds:
                    trunc_r = dg.detect_gap_undercuts(prefix, threshold_atr=thr, include_untested=inc_unt, lookback_bars=None)
                    expected_ev = [e for e in full_by_thr[thr].events if e.bar <= t]
                    self.assertEqual(trunc_r.events, expected_ev, f"Causality mismatch scope={scope} t={t} thr={thr}")
                    ev_snap = dg.evaluate_gap_undercut_state(st_t, threshold_atr=thr, gap_scope=scope)
                    self.assertEqual(
                        ev_snap["uc_gap_triggered"],
                        trunc_r.is_current_undercut,
                        f"Snapshot mismatch scope={scope} t={t} thr={thr}",
                    )


if __name__ == "__main__":
    unittest.main()
