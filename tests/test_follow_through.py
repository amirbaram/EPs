#!/usr/bin/env python3
"""tests/test_follow_through.py — Unit and integration tests for Follow-Through Tracker."""

import math
import unittest

import pandas as pd

import follow_through_engine as ft
import serve_optimized_ep as ep8787
import serve_setups as ss


def _make_bars(rows):
    idx = pd.date_range("2026-11-02", periods=len(rows), freq="B")
    return pd.DataFrame(rows, index=idx)


def _make_d5_bars(d1_high=12.0, d1_low=9.5, d1_close=11.5, fwd_rows=None):
    # 14 warm-up bars with constant TR=1.0 (H-L=1.0, O=10, C=10) + D1 bar (TR=2.5)
    # Sum of 14 TRs on D1 (bars 1..14) = 13*1.0 + 2.5 = 15.5 -> ATR14 = 15.5/14?
    # Better: make 13 warm-up bars TR=1.0 and D1 TR=1.0? No, keep D1 range 2.5 and pre-bars TR so ATR14 is exact:
    # 13 bars with H=10.5, L=9.5, O=10.0, C=10.0 (TR=1.0), plus D1 with H=12.0, L=9.5, C=11.5 (TR = max(2.5, 2.0, 0.5) = 2.5)
    # Wait: let's make 13 bars H=11.0, L=10.0, C=10.5 (TR=1.0), then D1: H=12.0, L=9.5, C=11.5 (TR=2.5) -> ATR14 = (13 + 2.5)/14
    # Even simpler: 14 bars with H=11.0, L=10.0, C=10.5 (all TR=1.0), except D1 at idx 13 has H=12.0, L=11.0, C=11.5 (TR=1.5)
    # Or make D1 have O=10.5, H=11.0, L=10.0, C=10.5 so TR=1.0 -> ATR14 == 1.0 exact!
    base = [
        {"open": 10.0, "high": 11.0, "low": 10.0, "close": 10.5, "volume": 1000}
        for _ in range(13)
    ]
    d1_bar = {"open": 10.5, "high": d1_high, "low": d1_low, "close": d1_close, "volume": 2000}
    rows = base + [d1_bar] + (fwd_rows or [])
    return _make_bars(rows), 13


class TestFollowThroughRuleEvaluation(unittest.TestCase):
    def test_pass_strictly_higher_high_higher_close_and_higher_low(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.5, "high": 12.05, "low": 9.8, "close": 11.9, "volume": 1100},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], True)
        self.assertEqual(res["outcome_detail"], "pass")
        self.assertEqual(res["status"], "evaluated")

    def test_pass_equal_low_with_higher_high_and_higher_close(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.0, "high": 12.2, "low": 9.5, "close": 12.1, "volume": 1100},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], True)
        self.assertEqual(res["outcome_detail"], "pass")

    def test_fail_hh_held_low_but_equal_close(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.2, "high": 12.3, "low": 9.9, "close": 11.5, "volume": 1100},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "hh_no_hc")

    def test_fail_hh_held_low_but_lower_close(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.6, "high": 12.4, "low": 9.6, "close": 11.2, "volume": 1100},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "hh_no_hc")

    def test_fail_equal_high_even_with_higher_low_and_close(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.2, "high": 12.0, "low": 10.0, "close": 11.8, "volume": 1100},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "inside_bar")

    def test_fail_inside_bar(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.0, "high": 11.8, "low": 10.1, "close": 11.6, "volume": 900},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "inside_bar")

    def test_fail_outside_bar(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.0, "high": 12.5, "low": 9.4, "close": 12.2, "volume": 1300},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "outside_bar")

    def test_fail_lower_low_breakdown(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.0, "high": 11.7, "low": 9.1, "close": 9.2, "volume": 1400},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "lower_low")

    def test_pending_latest_bar(self):
        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
        ])
        res = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertFalse(res["has_enough_info"])
        self.assertIsNone(res["passed"])
        self.assertEqual(res["status"], "pending")
        self.assertEqual(res["outcome_detail"], "pending")

    def test_missing_or_nan_bars(self):
        res_none = ft.evaluate_next_day_hh_no_ll(None, 0)
        self.assertFalse(res_none["has_enough_info"])
        self.assertEqual(res_none["status"], "missing_bars")

        bars = _make_bars([
            {"open": 10.0, "high": 12.0, "low": 9.5, "close": 11.5, "volume": 1000},
            {"open": 11.0, "high": float("nan"), "low": 10.0, "close": 11.2, "volume": 1000},
        ])
        res_nan = ft.evaluate_next_day_hh_no_ll(bars, 0)
        self.assertFalse(res_nan["has_enough_info"])
        self.assertEqual(res_nan["status"], "missing_bars")

    def test_d5_pass_low_held_and_2atr_reached_exact_boundary(self):
        # D1: high=11.0, low=10.0, close=10.5 -> ATR14 = 1.0 exact, 2*ATR target = 13.0
        fwd = [
            {"open": 10.5, "high": 11.5, "low": 10.0, "close": 11.2, "volume": 1000},  # exact equal low allowed
            {"open": 11.2, "high": 12.2, "low": 10.8, "close": 12.0, "volume": 1000},
            {"open": 12.0, "high": 13.0, "low": 11.5, "close": 12.8, "volume": 1000},  # exact +2.0*ATR hit
            {"open": 12.8, "high": 12.9, "low": 12.1, "close": 12.5, "volume": 1000},
            {"open": 12.5, "high": 12.7, "low": 12.0, "close": 12.6, "volume": 1000},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd)
        res = ft.evaluate_d5_atr_ext(bars, idx, atr_mult=2.0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], True)
        self.assertEqual(res["outcome_detail"], "pass")
        self.assertEqual(res["d1_atr14"], 1.0)
        self.assertEqual(res["d5_target_price"], 13.0)

    def test_d5_custom_atr_mult_sensitivity(self):
        # Max high over D+1..D+5 is 13.0 (+2.0*ATR above 11.0)
        fwd = [
            {"open": 10.5, "high": 12.0, "low": 10.2, "close": 11.8, "volume": 1000},
            {"open": 11.8, "high": 13.0, "low": 11.0, "close": 12.5, "volume": 1000},
            {"open": 12.5, "high": 12.8, "low": 11.5, "close": 12.2, "volume": 1000},
            {"open": 12.2, "high": 12.6, "low": 11.4, "close": 12.1, "volume": 1000},
            {"open": 12.1, "high": 12.4, "low": 11.3, "close": 12.0, "volume": 1000},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd)
        r_pass = ft.evaluate_d5_atr_ext(bars, idx, atr_mult=1.5)
        self.assertIs(r_pass["passed"], True)
        self.assertEqual(r_pass["outcome_detail"], "pass")

        r_short = ft.evaluate_d5_atr_ext(bars, idx, atr_mult=2.5)
        self.assertIs(r_short["passed"], False)
        self.assertEqual(r_short["outcome_detail"], "held_short")

    def test_d5_fail_violated_low_even_when_target_reached(self):
        fwd = [
            {"open": 10.5, "high": 10.8, "low": 9.95, "close": 10.2, "volume": 1000},  # violates D1 low 10.0
            {"open": 10.2, "high": 13.5, "low": 10.1, "close": 13.2, "volume": 1000},  # hits > 13.0 later
            {"open": 13.2, "high": 13.4, "low": 12.5, "close": 13.0, "volume": 1000},
            {"open": 13.0, "high": 13.3, "low": 12.6, "close": 12.9, "volume": 1000},
            {"open": 12.9, "high": 13.1, "low": 12.4, "close": 12.8, "volume": 1000},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd)
        res = ft.evaluate_d5_atr_ext(bars, idx, atr_mult=2.0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "violated_hit")

    def test_d5_fail_violated_low_without_target(self):
        fwd = [
            {"open": 10.5, "high": 11.2, "low": 9.8, "close": 10.0, "volume": 1000},
            {"open": 10.0, "high": 10.5, "low": 9.5, "close": 9.7, "volume": 1000},
            {"open": 9.7, "high": 10.2, "low": 9.6, "close": 9.9, "volume": 1000},
            {"open": 9.9, "high": 10.4, "low": 9.7, "close": 10.1, "volume": 1000},
            {"open": 10.1, "high": 10.6, "low": 9.8, "close": 10.3, "volume": 1000},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd)
        res = ft.evaluate_d5_atr_ext(bars, idx, atr_mult=2.0)
        self.assertTrue(res["has_enough_info"])
        self.assertIs(res["passed"], False)
        self.assertEqual(res["outcome_detail"], "violated_low")

    def test_d5_pending_fewer_than_5_forward_bars(self):
        fwd4 = [
            {"open": 10.5, "high": 14.0, "low": 10.2, "close": 13.8, "volume": 1000},
            {"open": 13.8, "high": 14.2, "low": 13.0, "close": 13.9, "volume": 1000},
            {"open": 13.9, "high": 14.1, "low": 13.2, "close": 13.5, "volume": 1000},
            {"open": 13.5, "high": 13.8, "low": 13.1, "close": 13.6, "volume": 1000},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd4)
        res = ft.evaluate_d5_atr_ext(bars, idx, atr_mult=2.0)
        self.assertFalse(res["has_enough_info"])
        self.assertIsNone(res["passed"])
        self.assertEqual(res["status"], "pending")
        self.assertEqual(res["outcome_detail"], "pending")

    def test_d10_pass_3atr_and_5atr_with_low_held(self):
        # D1: high=11.0, low=10.0, close=10.5 -> ATR14 = 1.0 exact; 3*ATR=14.0, 5*ATR=16.0
        fwd10 = [
            {"open": 10.5, "high": 11.8, "low": 10.0, "close": 11.4, "volume": 1000},
            {"open": 11.4, "high": 12.5, "low": 10.9, "close": 12.1, "volume": 1000},
            {"open": 12.1, "high": 13.2, "low": 11.5, "close": 12.8, "volume": 1000},
            {"open": 12.8, "high": 13.9, "low": 12.0, "close": 13.4, "volume": 1000},
            {"open": 13.4, "high": 14.2, "low": 12.6, "close": 13.9, "volume": 1000},
            {"open": 13.9, "high": 14.8, "low": 13.2, "close": 14.5, "volume": 1000},
            {"open": 14.5, "high": 16.0, "low": 14.0, "close": 15.6, "volume": 1000},  # hits 5*ATR=16.0
            {"open": 15.6, "high": 15.9, "low": 14.8, "close": 15.1, "volume": 1000},
            {"open": 15.1, "high": 15.5, "low": 14.5, "close": 15.0, "volume": 1000},
            {"open": 15.0, "high": 15.4, "low": 14.6, "close": 15.2, "volume": 1000},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd10)
        r3 = ft.evaluate_d10_atr_ext(bars, idx, atr_mult=3.0)
        self.assertTrue(r3["has_enough_info"])
        self.assertIs(r3["passed"], True)
        self.assertEqual(r3["outcome_detail"], "pass")
        self.assertEqual(r3["d10_target_price"], 14.0)

        r5 = ft.evaluate_d10_atr_ext(bars, idx, atr_mult=5.0)
        self.assertTrue(r5["has_enough_info"])
        self.assertIs(r5["passed"], True)
        self.assertEqual(r5["outcome_detail"], "pass")
        self.assertEqual(r5["d10_target_price"], 16.0)

        r6 = ft.evaluate_d10_atr_ext(bars, idx, atr_mult=6.0)
        self.assertIs(r6["passed"], False)
        self.assertEqual(r6["outcome_detail"], "held_short")

    def test_d10_violated_hit_violated_low_and_pending(self):
        fwd_viol_hit = [
            {"open": 10.5, "high": 11.0, "low": 9.9, "close": 10.2, "volume": 1000},  # breaks D1 low 10.0
        ] + [
            {"open": 10.2 + i * 0.4, "high": 15.0, "low": 10.1, "close": 14.0, "volume": 1000}
            for i in range(9)
        ]
        bars1, idx1 = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_viol_hit)
        r_vh = ft.evaluate_d10_atr_ext(bars1, idx1, atr_mult=3.0)
        self.assertIs(r_vh["passed"], False)
        self.assertEqual(r_vh["outcome_detail"], "violated_hit")

        fwd_viol_low = [
            {"open": 10.5, "high": 11.2, "low": 9.8, "close": 10.1, "volume": 1000}
            for _ in range(10)
        ]
        bars2, idx2 = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_viol_low)
        r_vl = ft.evaluate_d10_atr_ext(bars2, idx2, atr_mult=3.0)
        self.assertIs(r_vl["passed"], False)
        self.assertEqual(r_vl["outcome_detail"], "violated_low")

        bars9, idx9 = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_viol_low[:9])
        r_pend = ft.evaluate_d10_atr_ext(bars9, idx9, atr_mult=3.0)
        self.assertFalse(r_pend["has_enough_info"])
        self.assertIsNone(r_pend["passed"])
        self.assertEqual(r_pend["status"], "pending")

    def test_real_ep_allows_one_day_shakeout_below_d1_low(self):
        # D1: high=11.0, low=10.0, close=10.5, ATR14=1.0 -> struct_stop_px = min(9.75, 9.0) = 9.0
        # Day +1 shakes out intraday AND closes 1 day below D1 Low (low=9.6, close=9.8 > 9.0),
        # then Day +2 reclaims D1 Low and Day +3 hits +1.5xATR target (10.5 + 1.5 = 12.0).
        fwd = [
            {"open": 10.4, "high": 10.6, "low": 9.6, "close": 9.8, "volume": 1200},
            {"open": 9.9, "high": 11.2, "low": 9.8, "close": 11.0, "volume": 1300},
            {"open": 11.0, "high": 12.2, "low": 10.9, "close": 12.0, "volume": 1500},
        ]
        bars, idx = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd)
        res = ft.simulate_real_ep_trade(bars, idx)
        self.assertTrue(res["real_settled_2d"])
        self.assertEqual(res["brk_real_ep"], 99)
        self.assertEqual(res["hit_15atr"], 3)
        self.assertEqual(res["real_ep_outcome"], "pass")
        self.assertGreater(res["real_r"], 1.0)

    def test_real_ep_stops_on_two_consec_closes_or_struct_stop_and_pending(self):
        # 2 consecutive closes below D1 Low (10.0), both still > struct_stop (9.0) -> stopped on bar 2
        fwd_2c = [
            {"open": 10.2, "high": 10.3, "low": 9.7, "close": 9.9, "volume": 1200},
            {"open": 9.9, "high": 10.0, "low": 9.5, "close": 9.6, "volume": 1200},
            {"open": 9.6, "high": 13.0, "low": 9.6, "close": 12.8, "volume": 1400},
        ]
        bars_2c, idx_2c = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_2c)
        r_2c = ft.simulate_real_ep_trade(bars_2c, idx_2c)
        self.assertEqual(r_2c["brk_2c_d1l"], 2)
        self.assertEqual(r_2c["brk_real_ep"], 2)
        self.assertEqual(r_2c["real_ep_outcome"], "violated_low")

        # 1 close strictly below struct_stop_px (9.0) -> stopped immediately on bar 1
        fwd_st = [
            {"open": 10.0, "high": 10.1, "low": 8.7, "close": 8.8, "volume": 1500},
            {"open": 8.9, "high": 12.5, "low": 8.9, "close": 12.0, "volume": 1500},
        ]
        bars_st, idx_st = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_st)
        r_st = ft.simulate_real_ep_trade(bars_st, idx_st)
        self.assertEqual(r_st["brk_close_struct"], 1)
        self.assertEqual(r_st["brk_real_ep"], 1)
        self.assertEqual(r_st["real_ep_outcome"], "violated_low")

        # Underwater >= -1.0R at end without triggering close stop -> unbiased violated_low
        fwd_uw = [
            {"open": 10.4, "high": 10.5, "low": 10.0, "close": 10.1, "volume": 1000},
            {"open": 10.1, "high": 10.2, "low": 9.4, "close": 9.45, "volume": 1000},
        ]
        bars_uw, idx_uw = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_uw)
        r_uw = ft.simulate_real_ep_trade(bars_uw, idx_uw)
        self.assertLessEqual(r_uw["real_r"], -1.0)
        self.assertEqual(r_uw["real_ep_outcome"], "violated_low")

        # Pending when < 2 forward bars
        bars_1, idx_1 = _make_d5_bars(d1_high=11.0, d1_low=10.0, d1_close=10.5, fwd_rows=fwd_uw[:1])
        r_pend = ft.simulate_real_ep_trade(bars_1, idx_1)
        self.assertFalse(r_pend["real_settled_2d"])
        self.assertEqual(r_pend["real_ep_outcome"], "pending")


class TestFollowThroughEngineAndAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = ss.app.test_client()
        ft.get_ep_events_df()

    def test_summary_and_outcome_conservation(self):
        res = ft.analyze_ep_follow_through(scope="all_eligible", window="35d", group_by="subtype")
        s = res["summary"]
        self.assertGreater(s["eligible_count"], 0)
        self.assertEqual(s["passed_count"] + s["failed_count"], s["eligible_count"])
        self.assertEqual(
            s["eligible_count"] + s["pending_count"] + s["missing_bars_count"],
            s["total_events"],
        )
        ob = s["outcome_breakdown"]
        self.assertEqual(ob["pass"]["count"], s["passed_count"])
        self.assertEqual(
            ob["hh_no_hc"]["count"] + ob["inside_bar"]["count"] + ob["outside_bar"]["count"] + ob["lower_low"]["count"],
            s["failed_count"],
        )
        expected_pct = round((s["passed_count"] / s["eligible_count"]) * 100.0, 1)
        self.assertEqual(s["follow_through_pct"], expected_pct)

    def test_d5_rule_conservation_and_atr_mult_monotonicity(self):
        r2 = ft.analyze_ep_follow_through(rule_id="d5_atr_ext", atr_mult=2.0, scope="all_eligible", window="60d", group_by="subtype")
        s = r2["summary"]
        self.assertGreater(s["eligible_count"], 0)
        self.assertEqual(s["passed_count"] + s["failed_count"], s["eligible_count"])
        self.assertEqual(
            s["eligible_count"] + s["pending_count"] + s["missing_bars_count"],
            s["total_events"],
        )
        ob = s["outcome_breakdown"]
        self.assertEqual(ob["pass"]["count"], s["passed_count"])
        self.assertEqual(
            ob["held_short"]["count"] + ob["violated_hit"]["count"] + ob["violated_low"]["count"],
            s["failed_count"],
        )
        self.assertEqual(sum(g["eligible_count"] for g in r2["groups"]), s["eligible_count"])

        r_def5 = ft.analyze_ep_follow_through(rule_id="d5_atr_ext", scope="all_eligible", window="60d")
        self.assertEqual(r_def5["atr_mult"], 1.5)

        r1 = ft.analyze_ep_follow_through(rule_id="d5_atr_ext", atr_mult=1.0, scope="all_eligible", window="60d")
        r3 = ft.analyze_ep_follow_through(rule_id="d5_atr_ext", atr_mult=3.0, scope="all_eligible", window="60d")
        self.assertGreaterEqual(r1["summary"]["passed_count"], r_def5["summary"]["passed_count"])
        self.assertGreaterEqual(r_def5["summary"]["passed_count"], r2["summary"]["passed_count"])
        self.assertGreaterEqual(r2["summary"]["passed_count"], r3["summary"]["passed_count"])

    def test_d10_rule_conservation_monotonicity_and_live_state(self):
        r3 = ft.analyze_ep_follow_through(
            rule_id="d10_atr_ext",
            atr_mult=3.0,
            scope="all_eligible",
            window="60d",
            min_close_pos=0.80,
            group_by="subtype",
        )
        s = r3["summary"]
        self.assertGreater(s["eligible_count"], 0)
        self.assertEqual(s["passed_count"] + s["failed_count"], s["eligible_count"])
        self.assertEqual(s["eligible_count"] + s["pending_count"] + s["missing_bars_count"], s["total_events"])
        self.assertIsNotNone(s["low_held_pct"])
        self.assertGreaterEqual(s["low_held_pct"], 0.0)
        self.assertLessEqual(s["low_held_pct"], 100.0)

        ob = s["outcome_breakdown"]
        self.assertEqual(ob["pass"]["count"], s["passed_count"])
        self.assertEqual(
            ob["held_short"]["count"] + ob["violated_hit"]["count"] + ob["violated_low"]["count"],
            s["failed_count"],
        )
        self.assertEqual(sum(g["eligible_count"] for g in r3["groups"]), s["eligible_count"])

        r_def10 = ft.analyze_ep_follow_through(rule_id="d10_atr_ext", scope="all_eligible", window="60d", min_close_pos=0.80)
        self.assertEqual(r_def10["atr_mult"], 2.0)

        r2 = ft.analyze_ep_follow_through(rule_id="d10_atr_ext", atr_mult=2.0, scope="all_eligible", window="60d", min_close_pos=0.80)
        r5 = ft.analyze_ep_follow_through(rule_id="d10_atr_ext", atr_mult=5.0, scope="all_eligible", window="60d", min_close_pos=0.80)
        self.assertEqual(r2["summary"]["passed_count"], r_def10["summary"]["passed_count"])
        self.assertGreaterEqual(r2["summary"]["passed_count"], s["passed_count"])
        self.assertGreaterEqual(s["passed_count"], r5["summary"]["passed_count"])

        st = ft.compute_live_state_briefing(min_close_pos=0.0)
        self.assertIn(st["verdict"], ("FAVORABLE", "SELECTIVE", "AVOID"))
        self.assertIn("d1_14d", st["horizons"])
        self.assertIn("d5_30d", st["horizons"])
        self.assertIn("d10_45d", st["horizons"])
        self.assertGreater(len(st["takeaways"]), 0)
        self.assertIn("broad_stats", st)
        self.assertIn("leader_stats", st)
        self.assertIn("by_type", st)
        self.assertIn("lifecycle_insights", st)
        for sk in ("classic", "ep9m", "bigmove", "dre"):
            self.assertIn(sk, st["by_type"])

        # Unbiased Two-Layer EP Landscape Gauge & Action Guidance assertions
        valid_tiers = ("BROAD TAILWIND", "CONSTRUCTIVE", "ROTATION / LEADERS", "SELECTIVE / CHOP", "BROAD HEADWIND")
        gauge = st["gauge"]
        self.assertIsNotNone(gauge["score"])
        self.assertGreaterEqual(gauge["score"], 0.0)
        self.assertLessEqual(gauge["score"], 100.0)
        self.assertIn(gauge["tier"], valid_tiers)
        self.assertIsNotNone(gauge.get("fast_score"))
        self.assertIsNotNone(gauge.get("swing_score"))
        for hk in ("d1_14d", "d5_30d", "d10_45d"):
            self.assertIsNotNone(st["horizons"][hk]["hist_pctile"])
            self.assertIsNotNone(st["horizons"][hk]["hist_p50"])
        self.assertEqual(st["horizons"]["d5_30d"]["atr_mult_primary"], 1.5)
        self.assertEqual(st["horizons"]["d10_45d"]["atr_mult_primary"], 2.0)

        act = st["action_guidance"]
        self.assertTrue(act["sizing"])
        self.assertGreater(len(act["take_rules"]), 0)
        self.assertGreater(len(act["avoid_rules"]), 0)

        # Sample-size guard on Working Themes: >= 3 EPs and >= 2 distinct stocks
        for r in st["leading_groups"]:
            self.assertFalse(r["is_thin_sample"])
            self.assertGreaterEqual(r["episodes"], 3)
            self.assertGreaterEqual(r["stocks"], 2)
        for r in st["watch_thin_groups"]:
            self.assertTrue(r["is_thin_sample"])
            self.assertEqual(r["sample_confidence"], "Thin")
            self.assertEqual(r["episodes"], 2)

        # Real EP follow-through rules conservation check
        for ep_r_id in ("ep_real_ft", "ep_fast_15a10d", "ep_swing_2a20d"):
            rr = ft.analyze_ep_follow_through(rule_id=ep_r_id, scope="all_eligible", window="60d", group_by="eff_group", min_group_n=1)
            rs = rr["summary"]
            self.assertGreater(rs["eligible_count"], 0)
            self.assertEqual(rs["passed_count"] + rs["failed_count"], rs["eligible_count"])
            ob_r = rs["outcome_breakdown"]
            self.assertEqual(ob_r["pass"]["count"] + ob_r["held_short"]["count"] + ob_r["violated_low"]["count"], rs["eligible_count"])

    def test_group_by_dimensions_partition_eligible(self):
        dims = ("eff_group", "subtype", "spdr_sector", "sector", "theme", "archetype", "stage2", "market_regime", "gap_bucket", "rs_bucket")
        for dim in dims:
            res = ft.analyze_ep_follow_through(scope="all_eligible", window="35d", group_by=dim, min_group_n=1)
            s = res["summary"]
            groups = res["groups"]
            self.assertGreater(len(groups), 0, f"Empty groups for {dim}")
            self.assertEqual(sum(g["eligible_count"] for g in groups), s["eligible_count"], f"Eligible mismatch for {dim}")
            self.assertEqual(sum(g["passed_count"] for g in groups), s["passed_count"], f"Passed mismatch for {dim}")
            self.assertEqual(sum(g["pending_count"] for g in groups), s["pending_count"], f"Pending mismatch for {dim}")

    def test_scope_switcher_and_watchlist_parity(self):
        r_elig = ft.analyze_ep_follow_through(scope="all_eligible", window="35d")
        self.assertFalse(r_elig["survivorship_warning"])

        r_raw = ft.analyze_ep_follow_through(scope="raw_study", window="35d")
        self.assertGreaterEqual(r_raw["summary"]["total_events"], r_elig["summary"]["total_events"])

        r_wl = ft.analyze_ep_follow_through(scope="watchlist", max_events=500)
        self.assertTrue(r_wl["survivorship_warning"])
        wl_syms = {x["symbol"] for x in ep8787.get_active_watchlist()}
        ft_wl_syms = {x["symbol"] for x in r_wl["events"]}
        self.assertEqual(ft_wl_syms, wl_syms)

    def test_window_monotonicity_and_timeseries_bounds(self):
        counts = []
        for win in ("5d", "20d", "60d", "1y", "all"):
            r = ft.analyze_ep_follow_through(scope="all_eligible", window=win)
            counts.append(r["summary"]["total_events"])
        self.assertEqual(counts, sorted(counts), f"Expected monotonic window counts, got {counts}")

        r_60 = ft.analyze_ep_follow_through(scope="all_eligible", window="60d", rolling_days=10)
        self.assertGreater(len(r_60["timeseries"]), 0)
        for pt in r_60["timeseries"]:
            self.assertGreaterEqual(pt["rolling_ft_pct"], 0.0)
            self.assertLessEqual(pt["rolling_ft_pct"], 100.0)
            self.assertFalse(math.isnan(pt["rolling_ft_pct"]))

    def test_drill_down_and_outcome_filter(self):
        r = ft.analyze_ep_follow_through(
            scope="all_eligible",
            window="35d",
            group_by="subtype",
            drill_value="Classic EP",
            outcome_filter="pass",
            max_events=500,
        )
        self.assertGreater(len(r["events"]), 0)
        for ev in r["events"]:
            self.assertEqual(ev["subtype_label"], "Classic EP")
            self.assertTrue(ev["has_enough_info"])
            self.assertIs(ev["passed"], True)
            self.assertEqual(ev["outcome_detail"], "pass")

    def test_flask_routes_and_ui_elements(self):
        resp_html = self.client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        html = resp_html.data.decode("utf-8")
        for tok in (
            "tab_follow_through",
            "ft_view",
            "ft_state_banner",
            "ft_gauge_bar",
            "ft_action_box",
            "ft_state_watch",
            "sel_ep_ft",
            "ep_ft_badge",
            "ft_filter",
            "setFtAtrPreset(1.5)",
            "ft_cpos",
            "ft_rule",
            "ft_atr_mult",
            "d5_atr_ext",
            "d10_atr_ext",
            "ep_real_ft",
            "ep_fast_15a10d",
            "ep_swing_2a20d",
            "ft_uc_dashboard",
            "ft_scope",
            "ft_window",
            "ft_group_by",
            "ft_trend_chart",
            "ft_event_chart",
            "openFollowThrough",
            "loadFollowThrough",
            "loadFollowThroughState",
            "onFtRuleChange",
        ):
            self.assertIn(tok, html, f"Missing Follow-Through UI token: {tok}")

        r_meta = self.client.get("/api/follow_through/meta")
        self.assertEqual(r_meta.status_code, 200)
        meta = r_meta.get_json()
        rule_ids = {r["id"] for r in meta["rules"]}
        self.assertIn("ep_real_ft", rule_ids)
        self.assertIn("ep_fast_15a10d", rule_ids)
        self.assertIn("ep_swing_2a20d", rule_ids)
        self.assertIn("next_day_hh_no_ll", rule_ids)
        self.assertIn("d5_atr_ext", rule_ids)
        self.assertIn("d10_atr_ext", rule_ids)

        valid_tiers = ("BROAD TAILWIND", "CONSTRUCTIVE", "ROTATION / LEADERS", "SELECTIVE / CHOP", "BROAD HEADWIND")
        for cpos_val in ("0.0", "0.65", "0.80"):
            r_st = self.client.get(f"/api/follow_through/state?setup=ep&min_close_pos={cpos_val}")
            self.assertEqual(r_st.status_code, 200)
            st_json = r_st.get_json()
            self.assertIn(st_json["verdict"], ("FAVORABLE", "SELECTIVE", "AVOID"))
            self.assertIn("horizons", st_json)
            self.assertIn("broad_stats", st_json)
            self.assertIn("leader_stats", st_json)
            self.assertIn(st_json["gauge"]["tier"], valid_tiers)
            self.assertIn("action_guidance", st_json)

        for scope in ("all_eligible", "watchlist", "raw_study"):
            r_ft = self.client.get(f"/api/follow_through?setup=ep&scope={scope}&window=35d&group_by=spdr_sector")
            self.assertEqual(r_ft.status_code, 200)
            payload = r_ft.get_json()
            self.assertEqual(payload["scope"], scope)
            self.assertIn("summary", payload)
            self.assertIn("groups", payload)
            self.assertIn("timeseries", payload)
            self.assertIn("events", payload)

        r_d5 = self.client.get("/api/follow_through?setup=ep&rule=d5_atr_ext&atr_mult=1.5&window=60d&group_by=subtype")
        self.assertEqual(r_d5.status_code, 200)
        d5_payload = r_d5.get_json()
        self.assertEqual(d5_payload["rule"]["id"], "d5_atr_ext")
        self.assertEqual(d5_payload["atr_mult"], 1.5)
        self.assertIn("held_short", d5_payload["summary"]["outcome_breakdown"])

        r_d10 = self.client.get("/api/follow_through?setup=ep&rule=d10_atr_ext&atr_mult=5.0&window=60d&min_close_pos=0.80&group_by=subtype")
        self.assertEqual(r_d10.status_code, 200)
        d10_payload = r_d10.get_json()
        self.assertEqual(d10_payload["rule"]["id"], "d10_atr_ext")
        self.assertEqual(d10_payload["atr_mult"], 5.0)
        self.assertIn("low_held_pct", d10_payload["summary"])

        r_bad = self.client.get("/api/follow_through?setup=uptrend")
        self.assertEqual(r_bad.status_code, 400)

        r_ch = self.client.get("/api/chart?symbol=SPY&setup=ep&ep_date=2026-11-12&center_date=2026-11-12&d2_date=2026-11-19&horizon_label=D%2B5")
        self.assertEqual(r_ch.status_code, 200)
        ch = r_ch.get_json()
        times = [c["time"] for c in ch["candles"]]
        self.assertIn("2026-11-12", times)
        self.assertTrue(any(m["time"] == "2026-11-19" and m["text"] == "D+5" for m in ch["markers"]))

        # Verify EP Setups live Follow-Through suggestion filters (/api/setups?setup=ep&ft_filter=...)
        ft_res = {}
        for mode in ("all", "suggested", "strong", "strong_grinding", "exclude_avoid", "avoid_only"):
            r_ep = self.client.get(f"/api/setups?setup=ep&min_dvol_m=0&ft_filter={mode}")
            self.assertEqual(r_ep.status_code, 200)
            ft_res[mode] = r_ep.get_json()
            self.assertIn("ft_state", ft_res[mode])
            self.assertIn(ft_res[mode]["ft_state"]["tier"], valid_tiers)

        self.assertEqual(ft_res["all"]["count"], ft_res["all"]["total_all"])
        self.assertEqual(ft_res["exclude_avoid"]["count"] + ft_res["avoid_only"]["count"], ft_res["all"]["count"])
        self.assertLessEqual(ft_res["strong"]["count"], ft_res["strong_grinding"]["count"])
        self.assertLessEqual(ft_res["strong_grinding"]["count"], ft_res["exclude_avoid"]["count"])
        tier_live = ft_res["all"]["ft_state"]["tier"]
        if tier_live in ("BROAD HEADWIND", "SELECTIVE / CHOP", "MEDIOCRE", "COLD"):
            self.assertLessEqual(ft_res["suggested"]["count"], ft_res["strong"]["count"])
        elif tier_live in ("CONSTRUCTIVE", "ROTATION / LEADERS"):
            self.assertLessEqual(ft_res["suggested"]["count"], ft_res["strong_grinding"]["count"])
        else:
            self.assertLessEqual(ft_res["suggested"]["count"], ft_res["exclude_avoid"]["count"])
        for x in ft_res["strong"]["items"]:
            self.assertEqual(x["ft_bucket"], "strong")
        for x in ft_res["avoid_only"]["items"]:
            self.assertEqual(x["ft_bucket"], "avoid")

    def test_ep_ft_filter_logic_across_regimes(self):
        ctx = {
            "strong_sectors": {"XLY · Consumer Disc"},
            "grinding_sectors": set(),
            "strong_themes": {"retail"},
            "grinding_themes": {"software"},
            "weak_sectors": {"XLK · Technology"},
            "weak_themes": {"software - infrastructure"},
            "thin_sectors": {"XLRE · Real Estate"},
            "thin_themes": {"pharma"},
        }
        # Theme precedence overrides broad sector
        c_sw = ft.classify_ep_item_ft({"symbol": "T1", "sector": "Technology", "theme": "Software"}, ctx)
        self.assertEqual(c_sw["ft_bucket"], "grinding")
        c_inf = ft.classify_ep_item_ft({"symbol": "T2", "sector": "Technology", "theme": "Software - Infrastructure"}, ctx)
        self.assertEqual(c_inf["ft_bucket"], "avoid")
        c_xly = ft.classify_ep_item_ft({"symbol": "T3", "sector": "Restaurants", "theme": "Restaurants"}, ctx)
        self.assertEqual(c_xly["ft_bucket"], "strong")
        c_xlre = ft.classify_ep_item_ft({"symbol": "T4", "sector": "Real Estate", "theme": "REIT"}, ctx)
        self.assertEqual(c_xlre["ft_bucket"], "watch_thin")

        # Regime-adaptive "suggested" matching rules
        self.assertTrue(ft.matches_ep_ft_filter("strong", 0.85, "suggested", "MEDIOCRE"))
        self.assertFalse(ft.matches_ep_ft_filter("strong", 0.75, "suggested", "MEDIOCRE"))
        self.assertFalse(ft.matches_ep_ft_filter("grinding", 0.90, "suggested", "MEDIOCRE"))
        self.assertTrue(ft.matches_ep_ft_filter("grinding", 0.85, "suggested", "CONSTRUCTIVE"))
        self.assertTrue(ft.matches_ep_ft_filter("grinding", 0.70, "suggested", "ROTATION / LEADERS"))
        self.assertTrue(ft.matches_ep_ft_filter("neutral", 0.70, "suggested", "BROAD TAILWIND"))
        self.assertFalse(ft.matches_ep_ft_filter("avoid", 0.95, "suggested", "HOT"))


if __name__ == "__main__":
    unittest.main()
