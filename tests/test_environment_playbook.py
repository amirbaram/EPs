#!/usr/bin/env python3
"""tests/test_environment_playbook.py — Unit and integration tests for General Environment Playbook."""

import json
import unittest

import environment_playbook as env_pb
import serve_setups as ss


def _mk_state(
    as_of: str,
    tier: str,
    score: float,
    color: str,
    verdict: str,
    broad: dict,
    leader: dict,
    leading_groups: list,
    weak_groups: list,
    by_type: dict,
    style_verdict: str = "Strong closes outperform",
):
    return {
        "as_of_date": as_of,
        "verdict": verdict,
        "color": color,
        "gauge": {
            "score": score,
            "fast_score": score,
            "swing_score": score,
            "tier": tier,
        },
        "broad_stats": broad,
        "leader_stats": leader,
        "leading_groups": leading_groups,
        "weak_groups": weak_groups,
        "by_type": by_type,
        "lifecycle_insights": {"style_verdict": style_verdict},
    }


class TestSynthesizeEnvironmentPlaybook(unittest.TestCase):
    def test_rotation_regime_confluence_mixed_note_and_ranking(self):
        uc_st = _mk_state(
            "2026-12-04", "ROTATION / LEADERS", 68.0, "cyan", "SELECTIVE",
            {"n": 500, "stocks": 380, "worked_pct": 50.5, "avg_ret_pct": 3.1},
            {"n": 170, "stocks": 120, "worked_pct": 66.5, "avg_ret_pct": 6.9, "theme_count": 3},
            [
                {"name": "Cybersecurity", "status": "Strong", "worked_pct": 87.5, "avg_ret_pct": 15.0, "stocks": 5},
                {"name": "Pharma", "status": "Strong", "worked_pct": 66.7, "avg_ret_pct": 6.3, "stocks": 18},
                {"name": "Software", "status": "Strong", "worked_pct": 64.3, "avg_ret_pct": 6.4, "stocks": 58},
            ],
            [
                {"name": "Banks", "status": "Failing", "avg_ret_pct": -3.9, "stocks": 5},
            ],
            {
                "ma": {"label": "MA Undercut", "worked_pct": 48.7, "avg_ret_pct": 3.1, "n": 400},
                "pivot_low": {"label": "Pivot Low Undercut", "worked_pct": 59.6, "avg_ret_pct": 4.2, "n": 200},
            },
        )
        bo_st = _mk_state(
            "2026-12-04", "CONSTRUCTIVE", 59.7, "green", "FAVORABLE",
            {"n": 60, "stocks": 58, "worked_pct": 64.0, "avg_r": 0.36, "avg_ret_pct": 2.3},
            {"n": 25, "stocks": 24, "worked_pct": 88.0, "avg_r": 1.36, "avg_ret_pct": 6.7, "theme_count": 3},
            [
                {"name": "Pharma", "status": "Strong", "worked_pct": 33.3, "avg_r": 3.27, "avg_ret_pct": 17.6, "stocks": 2},
                {"name": "Software", "status": "Strong", "worked_pct": 30.0, "avg_r": 1.66, "avg_ret_pct": 8.6, "stocks": 10},
                {"name": "Diagnostics & Research", "status": "Grinding", "worked_pct": 25.0, "avg_r": 0.65, "avg_ret_pct": 3.3, "stocks": 4},
            ],
            [
                {"name": "Banks", "status": "Failing", "avg_r": -1.85, "avg_ret_pct": -4.0, "stocks": 2},
            ],
            {
                "qm_breakout": {"label": "QM Breakout", "worked_pct": 64.0, "avg_r": 0.46, "avg_ret_pct": 2.4, "n": 50},
                "flat_base": {"label": "Flat Base", "worked_pct": 37.5, "avg_r": -0.91, "avg_ret_pct": -2.1, "n": 8},
            },
        )
        ep_st = _mk_state(
            "2026-12-04", "ROTATION / LEADERS", 53.6, "cyan", "SELECTIVE",
            {"n": 240, "stocks": 208, "worked_pct": 41.7, "avg_r": -0.02, "avg_ret_pct": -0.6},
            {"n": 55, "stocks": 44, "worked_pct": 67.3, "avg_r": 1.40, "avg_ret_pct": 7.2, "theme_count": 2},
            [
                {"name": "Cybersecurity", "status": "Strong", "worked_pct": 100.0, "avg_r": 5.16, "avg_ret_pct": 33.7, "stocks": 4},
                {"name": "Pharma", "status": "Strong", "worked_pct": 66.7, "avg_r": 3.84, "avg_ret_pct": 21.5, "stocks": 2},
            ],
            [
                {"name": "Diagnostics & Research", "status": "Failing", "avg_r": -2.67, "avg_ret_pct": -11.6, "stocks": 2},
            ],
            {
                "bigmove": {"label": "Big Move EP", "worked_pct": 66.7, "avg_r": 1.49, "avg_ret_pct": 4.7, "n": 9},
                "dre": {"label": "Delayed Reaction (DRE)", "worked_pct": 40.0, "avg_r": -0.16, "avg_ret_pct": -1.3, "n": 170},
            },
        )

        pb = env_pb.synthesize_environment_playbook(ep_st, uc_st, bo_st)
        self.assertEqual(pb["tier"], "ROTATION / LEADERS")
        self.assertEqual(pb["color"], "cyan")
        self.assertAlmostEqual(pb["composite_score"], round(0.40 * 68.0 + 0.35 * 59.7 + 0.25 * 53.6, 1), places=1)
        self.assertEqual(len(pb["setup_rankings"]), 3)
        self.assertEqual(pb["setup_rankings"][0]["role"], "#1 Primary Focus")

        conf_names = {c["name"]: c["family_count"] for c in pb["confluence_working"]}
        self.assertEqual(conf_names["Pharma"], 3)
        self.assertEqual(conf_names["Cybersecurity"], 2)
        self.assertEqual(conf_names["Software"], 2)

        # Diagnostics & Research is Grinding in BO and Failing in EP -> mixed_themes, NOT universal multi-broken
        mixed_names = {m["name"]: m["mixed_note"] for m in pb["mixed_themes"]}
        self.assertIn("Diagnostics & Research", mixed_names)
        self.assertIn("Working in BO".lower(), mixed_names["Diagnostics & Research"].lower())
        univ_broken = {b["name"]: b["family_count"] for b in pb["broken_themes"] if not b.get("mixed_note")}
        self.assertEqual(univ_broken.get("Banks"), 2)
        self.assertGreater(len(pb["action_plan"]["focus_points"]), 0)
        self.assertGreater(len(pb["action_plan"]["avoid_points"]), 0)

    def test_tailwind_and_headwind_extremes(self):
        good = _mk_state(
            "2026-05-01", "BROAD TAILWIND", 82.0, "green", "FAVORABLE",
            {"n": 100, "worked_pct": 75.0, "avg_ret_pct": 6.0},
            {"n": 60, "stocks": 40, "worked_pct": 85.0, "avg_ret_pct": 10.0, "theme_count": 4},
            [{"name": "Semiconductors", "status": "Strong", "worked_pct": 85.0, "avg_r": 2.0, "avg_ret_pct": 10.0, "stocks": 15}],
            [],
            {"ma": {"label": "MA Undercut", "worked_pct": 75.0, "avg_ret_pct": 6.0, "n": 100}},
        )
        pb_good = env_pb.synthesize_environment_playbook(good, good, good)
        self.assertEqual(pb_good["tier"], "BROAD TAILWIND")
        self.assertEqual(pb_good["posture"], "PRESS")
        self.assertEqual(pb_good["color"], "green")

        bad = _mk_state(
            "2022-09-30", "BROAD HEADWIND", 20.0, "red", "AVOID",
            {"n": 100, "worked_pct": 25.0, "avg_r": -0.8, "avg_ret_pct": -5.0},
            {"n": 0, "stocks": 0, "worked_pct": 0.0, "avg_r": 0.0, "avg_ret_pct": 0.0, "theme_count": 0},
            [],
            [{"name": "Software", "status": "Failing", "avg_r": -1.5, "avg_ret_pct": -7.0, "stocks": 12}],
            {"flat_base": {"label": "Flat Base", "worked_pct": 20.0, "avg_r": -0.8, "avg_ret_pct": -5.0, "n": 20}},
        )
        pb_bad = env_pb.synthesize_environment_playbook(bad, bad, bad)
        self.assertEqual(pb_bad["tier"], "BROAD HEADWIND")
        self.assertEqual(pb_bad["posture"], "DEFENSIVE")
        self.assertEqual(pb_bad["color"], "red")


class TestLivePlaybookRouteAndUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = ss.app.test_client()

    def test_api_playbook_and_html_tokens(self):
        r = self.client.get("/api/playbook")
        self.assertEqual(r.status_code, 200)
        raw = r.data.decode("utf-8")
        self.assertNotIn("NaN", raw)
        self.assertNotIn("Infinity", raw)
        d = json.loads(raw)
        self.assertIn(d["tier"], ("BROAD TAILWIND", "CONSTRUCTIVE", "ROTATION / LEADERS", "SELECTIVE / CHOP", "BROAD HEADWIND"))
        self.assertEqual(len(d["setup_rankings"]), 3)
        self.assertGreaterEqual(d["composite_score"], 0.0)
        self.assertLessEqual(d["composite_score"], 100.0)
        self.assertGreater(len(d["action_plan"]["focus_points"]), 0)

        html = self.client.get("/").data.decode("utf-8")
        for tok in (
            "btn_playbook_gauge",
            "env_gauge_txt",
            "env_gauge_needle",
            "playbook_backdrop",
            "playbook_panel",
            "openPlaybookPanel",
            "loadPlaybookGauge",
            "jumpFromPlaybookSetup",
            "jumpFromPlaybookFT",
        ):
            self.assertIn(tok, html, f"Missing Playbook UI token: {tok}")


if __name__ == "__main__":
    unittest.main()
