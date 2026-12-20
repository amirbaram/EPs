#!/usr/bin/env python3
"""tests/test_undercut_follow_through.py — Unit and integration tests for Undercut Follow-Through Engine & UI."""

import unittest

import numpy as np

import labels
import serve_setups as ss
import undercut_follow_through_engine as uc_ft


class TestSimulateUndercutTrade(unittest.TestCase):
    def test_r_eff_floor_and_r_targets(self):
        n = 22
        highs = np.full(n, 101.2, dtype=float)
        lows = np.full(n, 99.95, dtype=float)
        closes = np.full(n, 100.5, dtype=float)
        highs[1] = 101.0
        highs[2] = 102.1
        highs[4] = 103.1
        highs[6] = 104.5

        res = uc_ft.simulate_undercut_trade(0, 100.0, 99.9, 2.0, highs, lows, closes, n)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["risk_eff_pct"], 1.0, places=2)
        self.assertTrue(res["d5_elig"])
        self.assertTrue(res["d10_elig"])
        self.assertTrue(res["d20_elig"])
        self.assertTrue(res["d20_low_held"])
        self.assertTrue(res["hit_2r_eff_20d"])
        self.assertTrue(res["hit_3r_eff_20d"])
        self.assertEqual(res["real_r_2r_20d"], 2.0)
        self.assertEqual(res["real_r_3r_20d"], 3.0)
        self.assertTrue(res["hit_20atr_10d"])
        self.assertTrue(res["hit_20atr_20d"])

    def test_conservative_stop_before_target_same_bar_tie_break(self):
        n = 22
        highs = np.full(n, 100.5, dtype=float)
        lows = np.full(n, 99.0, dtype=float)
        closes = np.full(n, 100.2, dtype=float)
        lows[3] = 97.9
        highs[3] = 107.0

        res = uc_ft.simulate_undercut_trade(0, 100.0, 98.0, 2.0, highs, lows, closes, n)
        self.assertIsNotNone(res)
        self.assertFalse(res["d5_low_held"])
        self.assertFalse(res["hit_2r_eff_20d"])
        self.assertTrue(res["stop_2r_eff_20d"])
        self.assertFalse(res["hit_3r_eff_20d"])
        self.assertTrue(res["stop_3r_eff_20d"])
        self.assertEqual(res["real_r_3r_20d"], -1.0)
        self.assertFalse(res["hit_20atr_10d"])
        self.assertFalse(res["hit_20atr_20d"])

    def test_close_based_structural_stop_and_early_settlement(self):
        # entry=100.0, stop_px=98.5, atr=2.0 -> struct_stop_px = min(98.5 - 0.5, 98.0) = 98.0
        # Day 1 dips intraday to 98.4 (below stop_px) and even touches 97.8, but CLOSES at 98.8 (> struct_stop_px=98.0).
        # Day 3 rallies to 103.5 (+1.75*ATR, target=103.0) with only 4 total forward bars -> early-settled & worked!
        n = 5
        highs = np.array([100.5, 100.2, 101.0, 103.5, 104.0], dtype=float)
        lows = np.array([98.5, 97.8, 99.2, 100.5, 102.0], dtype=float)
        closes = np.array([100.0, 98.8, 100.4, 103.1, 103.6], dtype=float)
        dates = ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]

        res = uc_ft.simulate_undercut_trade(0, 100.0, 98.5, 2.0, highs, lows, closes, n, dates=dates)
        self.assertIsNotNone(res)
        self.assertEqual(res["struct_stop_px"], 98.0)
        self.assertTrue(res["real_settled_15d"])
        self.assertTrue(res["real_worked_15d"])
        self.assertFalse(res["real_broke_15d"])
        self.assertEqual(res["real_end_date"], "2026-12-03")
        # Legacy strict intraday stop saw lows[1] < 98.5, while d5 is pending since n=5
        self.assertFalse(res["d5_elig"])

        # Now close below struct_stop_px=98.0 on Day 2 -> broke structure
        closes_broke = np.array([100.0, 98.8, 97.9, 99.0, 99.5], dtype=float)
        res_b = uc_ft.simulate_undercut_trade(0, 100.0, 98.5, 2.0, highs, lows, closes_broke, n, dates=dates)
        self.assertTrue(res_b["real_settled_15d"])
        self.assertFalse(res_b["real_worked_15d"])
        self.assertTrue(res_b["real_broke_15d"])
        self.assertEqual(res_b["real_end_date"], "2026-12-02")

    def test_pending_exclusion_when_insufficient_forward_bars(self):
        n = 8
        highs = np.full(n, 101.0, dtype=float)
        lows = np.full(n, 99.5, dtype=float)
        closes = np.full(n, 100.5, dtype=float)

        res = uc_ft.simulate_undercut_trade(0, 100.0, 99.0, 1.0, highs, lows, closes, n)
        self.assertIsNotNone(res)
        self.assertTrue(res["d5_elig"])
        self.assertFalse(res["d10_elig"])
        self.assertFalse(res["d20_elig"])
        self.assertIsNone(res["hit_3r_eff_10d"])
        self.assertIsNone(res["real_r_3r_20d"])
        self.assertIsNone(res["hit_20atr_10d"])


class TestGroupAndLabelMapping(unittest.TestCase):
    def test_consumer_cyclical_maps_to_xly(self):
        self.assertEqual(labels.spdr_of("Consumer Cyclical"), "XLY")
        self.assertEqual(labels.spdr_of("consumer cyclical"), "XLY")

    def test_resolve_all_groups_and_eff_group_consistency(self):
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "TGT"}), "Discount Stores")
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "ANF"}), "Apparel Retail")
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "SG"}), "Restaurants")
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "SN"}), "Household & Personal Products")
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "CRWD"}), "Cybersecurity")
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "NET"}), "Cloud")
        self.assertIn("Cybersecurity", uc_ft.resolve_all_groups("NET"))
        self.assertEqual(uc_ft.resolve_eff_group({"symbol": "NVDA"}), "Semiconductors")

        self.assertIn("Artificial Intelligence", uc_ft.resolve_all_groups("NVDA"))
        self.assertIn("Semiconductors", uc_ft.resolve_all_groups("NVDA"))
        self.assertNotIn("Retail", uc_ft.resolve_all_groups("TGT"))
        self.assertIn("Discount Stores", uc_ft.resolve_all_groups("TGT"))

        # Explicit fallback without symbol (unit dicts)
        self.assertEqual(uc_ft.resolve_eff_group({"theme": "General", "sector": "Restaurants"}), "Restaurants")


class TestUndercutAnalyticsAndBriefing(unittest.TestCase):
    def test_conservation_partitioning_universe_and_monotonicity(self):
        for rid in ("uc_real_ft", "uc_d5_15atr", "uc_d10_2atr", "uc_d20_2atr", "uc_d20_3r", "uc_d20_2r"):
            res = uc_ft.analyze_undercut_follow_through(
                setup="undercuts",
                rule_id=rid,
                window="35d",
                group_by="uc_type",
                universe="trending",
            )
            s = res["summary"]
            self.assertEqual(s["passed_count"] + s["failed_count"], s["eligible_count"], msg=f"Conservation failed for {rid}")
            grp_elig = sum(g["eligible_count"] for g in res["groups"])
            self.assertEqual(grp_elig, s["eligible_count"], msg=f"Group sum mismatch for {rid}")

        for gdim in ("eff_group", "stk_life", "thm_life", "uc_subtype"):
            res = uc_ft.analyze_undercut_follow_through(
                setup="undercuts",
                rule_id="uc_real_ft",
                window="60d",
                group_by=gdim,
                min_group_n=0,
                universe="trending",
            )
            self.assertEqual(sum(g["eligible_count"] for g in res["groups"]), res["summary"]["eligible_count"], msg=f"Partition mismatch on {gdim}")

        r_tr = uc_ft.analyze_undercut_follow_through(setup="undercuts", rule_id="uc_real_ft", window="35d", universe="trending")
        r_all = uc_ft.analyze_undercut_follow_through(setup="undercuts", rule_id="uc_real_ft", window="35d", universe="all")
        self.assertLess(r_tr["summary"]["eligible_count"], r_all["summary"]["eligible_count"])

        rates = []
        for mult in (1.5, 2.0, 3.0):
            r = uc_ft.analyze_undercut_follow_through(
                setup="undercuts",
                rule_id="uc_d10_2atr",
                atr_mult=mult,
                window="60d",
                universe="trending",
            )
            rates.append(r["summary"]["follow_through_pct"])
        self.assertGreaterEqual(rates[0], rates[1])
        self.assertGreaterEqual(rates[1], rates[2])

    def test_state_briefing_two_layer_contract(self):
        st = uc_ft.compute_undercut_state_briefing(uc_type="all")
        g = st["gauge"]
        self.assertGreaterEqual(g["score"], 0.0)
        self.assertLessEqual(g["score"], 100.0)
        self.assertIn(g["tier"], ("BROAD TAILWIND", "ROTATION / LEADERS", "SELECTIVE", "BROAD HEADWIND"))
        self.assertIn("worked_pct", st["broad_stats"])
        self.assertIn("worked_pct", st["leader_stats"])
        self.assertGreaterEqual(len(st["leading_groups"]), 1)
        self.assertEqual(set(st["by_type"].keys()), {"ma", "gap", "pivot_low"})
        lc = st["lifecycle_insights"]
        self.assertIn("market_wide", lc)
        self.assertIn("in_working_groups", lc)
        self.assertTrue(bool(lc.get("style_verdict")))
        ag = st["action_guidance"]
        self.assertTrue(bool(ag.get("sizing")))
        self.assertIsInstance(ag.get("take_rules"), list)
        self.assertIsInstance(ag.get("avoid_rules"), list)


class TestUndercutFlaskApiAndUi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = ss.app.test_client()

    def test_html_contains_undercut_ft_controls(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        html = r.get_data(as_text=True)
        for token in (
            "sel_st_ft",
            "st_ft_badge",
            "ft_uc_extra",
            "ft_uc_dashboard",
            "ft_univ",
            "uc_working_list",
            "uc_style_grid",
            "uc_type_grid",
            "onFtSetupChange",
            "setFtSetupTab",
            'value="undercuts"',
            'value="ma_undercut"',
            'value="gap_undercut"',
            'value="undercut_uptrend"',
        ):
            self.assertIn(token, html)

    def test_follow_through_meta_state_and_analysis_routes(self):
        rm = self.client.get("/api/follow_through/meta")
        self.assertEqual(rm.status_code, 200)
        meta = rm.get_json()
        enabled_ids = {s["id"] for s in meta["setups"] if s["enabled"]}
        self.assertTrue({"ep", "undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"}.issubset(enabled_ids))
        self.assertTrue(len(meta["undercut_rules"]) >= 6)
        self.assertTrue(len(meta["undercut_universes"]) >= 4)

        rs = self.client.get("/api/follow_through/state?setup=undercuts")
        self.assertEqual(rs.status_code, 200)
        st = rs.get_json()
        self.assertIn("gauge", st)
        self.assertIn("broad_stats", st)
        self.assertIn("leader_stats", st)
        self.assertIn("by_type", st)
        self.assertIn("lifecycle_insights", st)

        for setup in ("undercuts", "ma_undercut", "gap_undercut", "undercut_uptrend"):
            ra = self.client.get(f"/api/follow_through?setup={setup}&rule=uc_real_ft&universe=trending&window=35d&max_events=25")
            self.assertEqual(ra.status_code, 200, msg=f"Failed /api/follow_through for {setup}")
            data = ra.get_json()
            self.assertEqual(data["setup"], setup)
            self.assertEqual(data["rule"]["id"], "uc_real_ft")
            self.assertIn("summary", data)
            self.assertIn("groups", data)

        bad = self.client.get("/api/follow_through?setup=uptrend")
        self.assertEqual(bad.status_code, 400)

    def test_setups_ft_filter_modes_across_undercut_tabs(self):
        modes = ("all", "suggested", "strong", "strong_grinding", "exclude_avoid", "avoid_only")
        for setup in ("ma_undercut", "gap_undercut", "undercut_uptrend"):
            counts = {}
            for m in modes:
                resp = self.client.get(f"/api/setups?setup={setup}&min_dvol_m=0&ft_filter={m}")
                self.assertEqual(resp.status_code, 200)
                payload = resp.get_json()
                self.assertIn("ft_state", payload)
                counts[m] = payload["count"]
            self.assertLessEqual(counts["strong"], counts["strong_grinding"], msg=setup)
            self.assertLessEqual(counts["strong_grinding"], counts["all"], msg=setup)
            self.assertLessEqual(counts["suggested"], counts["all"], msg=setup)
            self.assertEqual(counts["exclude_avoid"] + counts["avoid_only"], counts["all"], msg=setup)


if __name__ == "__main__":
    unittest.main()
