#!/usr/bin/env python3
"""tests/test_breakout_follow_through.py — Unit and integration tests for Breakout Follow-Through Engine & UI."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import breakout_follow_through_engine as bo_ft
import serve_setups as ss


class TestSimulateBreakoutTrade(unittest.TestCase):
    def test_single_day_20ema_shakeout_not_killed_and_reaches_2atr(self):
        # Entry=100, ATR=2.0 -> +2xATR=104.0, hard_stop=min(96.0-0.5, 100-3.0)=95.5
        # Day 1 shakes out with ONE close (98.5) below 20 EMA (99.0), Day 2 reclaims (99.6),
        # Day 4 rallies to 105.0 -> hits +2xATR before 2 consecutive closes < 20 EMA -> Worked!
        n = 8
        highs = np.array([100.5, 99.8, 100.2, 102.0, 105.0, 105.5, 104.8, 105.2], dtype=float)
        lows = np.array([98.5, 97.9, 98.4, 99.5, 101.0, 103.0, 102.5, 103.5], dtype=float)
        closes = np.array([100.0, 98.5, 99.6, 101.8, 104.4, 105.1, 104.2, 104.9], dtype=float)
        e20 = np.full(n, 99.0, dtype=float)
        s50 = np.full(n, 94.0, dtype=float)
        dates = [f"2026-11-{10 + i:02d}" for i in range(n)]

        res = bo_ft.simulate_breakout_trade(0, 100.0, 98.5, 96.0, 2.0, highs, lows, closes, e20, s50, dates=dates)
        self.assertEqual(res["brk_2c_ema20"], 99)
        self.assertEqual(res["brk_real_bo"], 99)
        self.assertEqual(res["hit_20atr"], 4)
        self.assertEqual(res["real_bo_outcome"], "pass")
        self.assertTrue(res["real_worked_15d"])
        self.assertFalse(res["real_broke_15d"])
        self.assertGreater(res["real_ret_pct"], 0.0)

    def test_two_consecutive_closes_below_20ema_stops_out(self):
        n = 8
        highs = np.array([100.5, 99.5, 99.2, 100.0, 101.0, 101.5, 102.0, 102.0], dtype=float)
        lows = np.array([98.5, 98.2, 97.8, 97.5, 98.0, 98.5, 99.0, 99.0], dtype=float)
        closes = np.array([100.0, 98.5, 98.2, 98.8, 99.5, 100.2, 101.0, 101.5], dtype=float)
        e20 = np.full(n, 99.0, dtype=float)
        s50 = np.full(n, 94.0, dtype=float)
        dates = [f"2026-11-{10 + i:02d}" for i in range(n)]

        res = bo_ft.simulate_breakout_trade(0, 100.0, 98.5, 96.0, 2.0, highs, lows, closes, e20, s50, dates=dates)
        self.assertEqual(res["brk_2c_ema20"], 2)
        self.assertEqual(res["brk_real_bo"], 2)
        self.assertEqual(res["real_bo_outcome"], "violated_low")
        self.assertTrue(res["real_broke_15d"])
        self.assertEqual(res["real_end_date"], "2026-11-12")
        self.assertAlmostEqual(res["real_ret_pct"], -1.8, places=2)

    def test_single_close_below_50sma_or_hard_stop_breaks(self):
        n = 6
        highs = np.full(n, 100.5, dtype=float)
        lows = np.full(n, 98.0, dtype=float)
        closes = np.array([100.0, 96.2, 99.0, 99.5, 100.0, 100.5], dtype=float)
        e20 = np.full(n, 98.0, dtype=float)
        s50 = np.full(n, 96.5, dtype=float)  # Day 1 closes at 96.2 < 50 SMA
        dates = [f"2026-11-{10 + i:02d}" for i in range(n)]

        res = bo_ft.simulate_breakout_trade(0, 100.0, 98.0, 95.0, 2.0, highs, lows, closes, e20, s50, dates=dates)
        self.assertEqual(res["brk_sma50"], 1)
        self.assertEqual(res["brk_real_bo"], 1)
        self.assertEqual(res["real_bo_outcome"], "violated_low")

    def test_underwater_1r_without_stop_still_marks_violated(self):
        # Prevents winner-speed bias: a trade down <= -1.0R without hitting 2c<20E still counts as negative/broke
        n = 5
        highs = np.full(n, 100.2, dtype=float)
        lows = np.full(n, 97.2, dtype=float)
        closes = np.array([100.0, 99.2, 98.9, 98.1, 97.8], dtype=float)
        e20 = np.full(n, 97.5, dtype=float)
        s50 = np.full(n, 94.0, dtype=float)

        res = bo_ft.simulate_breakout_trade(0, 100.0, 98.5, 96.0, 2.0, highs, lows, closes, e20, s50)
        self.assertLessEqual(res["real_r"], -1.0)
        self.assertEqual(res["real_bo_outcome"], "violated_low")

    def test_pending_when_less_than_2_forward_bars(self):
        highs = np.array([100.5, 101.0], dtype=float)
        lows = np.array([98.5, 99.5], dtype=float)
        closes = np.array([100.0, 100.5], dtype=float)
        e20 = np.array([99.0, 99.2], dtype=float)
        s50 = np.array([95.0, 95.1], dtype=float)
        res = bo_ft.simulate_breakout_trade(0, 100.0, 98.5, 96.0, 2.0, highs, lows, closes, e20, s50)
        self.assertEqual(res["real_bo_outcome"], "pending")
        self.assertFalse(res["real_settled_2d"])


def _make_synthetic_bo_df(n_winners: int = 8, n_losers: int = 2, single_stock_repeat: bool = False) -> pd.DataFrame:
    rows = []
    # Keep entries within recent 25 days relative to latest date 2026-12-04
    base_dt = pd.Timestamp("2026-11-20")
    for idx in range(n_winners + n_losers):
        is_win = idx < n_winners
        sym = "ONLY1" if (single_stock_repeat and is_win) else f"SYM{idx}"
        grp = "Software - Infrastructure" if is_win else "Banks"
        d_str = (base_dt + pd.Timedelta(days=idx % 10)).strftime("%Y-%m-%d")
        rows.append({
            "symbol": sym,
            "entry_date": d_str,
            "setup": "qm_breakout" if idx % 3 != 1 else "high_tight_flag",
            "setup_label": "QM Breakout" if idx % 3 != 1 else "High Tight Flag",
            "state": "breakout",
            "state_label": "Vol-Confirmed",
            "entry_px": 100.0,
            "d1_high": 101.0,
            "d1_low": 98.0,
            "d1_close": 100.0,
            "d1_atr14": 4.0,
            "trigger": 99.5,
            "base_low": 94.0,
            "bo_day_chg_pct": 4.2 if is_win else 2.0,
            "close_pos": 0.85 if is_win else 0.35,
            "rvol": 1.9,
            "cons_bars": 12,
            "base_depth_pct": 11.0,
            "move_pct": 45.0,
            "pattern": "ascending_triangle",
            "fwd_bars": 15,
            "atr_pct": 4.0,
            "stop_px": 93.0,
            "struct_stop_px": 93.0,
            "d5_ret_pct": 5.0 if is_win else -4.0,
            "d10_ret_pct": 9.0 if is_win else -6.0,
            "d20_ret_pct": 12.0 if is_win else -7.0,
            "brk_2c_ema20": 99 if is_win else 4,
            "brk_sma50": 99,
            "brk_hard": 99,
            "brk_real_bo": 99 if is_win else 4,
            "hit_15atr": 3 if is_win else 99,
            "hit_20atr": 5 if is_win else 99,
            "real_ret_pct": 10.0 if is_win else -6.0,
            "real_r": 2.5 if is_win else -1.5,
            "real_mfe_pct": 14.0 if is_win else 1.0,
            "real_max_high": 114.0 if is_win else 101.0,
            "real_max_ext_atr": 3.5 if is_win else 0.25,
            "real_end_date": "2026-12-04",
            "real_bo_outcome": "pass" if is_win else "violated_low",
            "real_settled_2d": True,
            "real_worked_15d": is_win,
            "real_broke_15d": not is_win,
            "d10_elig": True,
            "d20_elig": False,
            "rs_score": 92.0 if is_win else 62.0,
            "ret_1m": 15.0 if is_win else -2.0,
            "ret_3m": 35.0 if is_win else 5.0,
            "ret_6m": 45.0 if is_win else 10.0,
            "dist_52w_high": -4.0 if is_win else -18.0,
            "adr_pct": 5.2 if is_win else 2.4,
            "dvol_m": 120.0,
            "above_50": True,
            "above_200": True,
            "stage2": True,
            "sector": grp,
            "theme": grp,
            "spy_above_50": True,
            "market_regime": "Bullish (SPY ≥ 50 SMA)",
            "spdr_code": "XLK" if is_win else "XLF",
            "spdr_sector": "XLK · Tech" if is_win else "XLF · Financials",
            "eff_group": grp,
            "all_groups": grp,
            "is_primary_all": True,
            "stk_life": "Established Near 52W (≤ 10%)",
            "year": "2026",
            "month": "2026-11",
            "rs_bucket": "90+" if is_win else "< 70",
            "adr_bucket": "Leader (5–8%)" if is_win else "Slow (< 3%)",
            "close_pos_bucket": "Elite (≥ 0.80)" if is_win else "Weak (< 0.50)",
            "base_depth_bucket": "Clean (10–18%)",
        })
    return pd.DataFrame(rows)


class TestBreakoutGaugeAndAPI(unittest.TestCase):
    def tearDown(self):
        bo_ft.invalidate_cache()

    def test_single_stock_repeat_cannot_create_working_theme(self):
        df = _make_synthetic_bo_df(n_winners=4, n_losers=0, single_stock_repeat=True)
        leading, watch, _ = bo_ft._summarize_bo_groups_for_briefing(df, group_mode="all_groups")
        self.assertEqual(leading, [])
        self.assertEqual(watch, [])

    def test_two_layer_verdict_tailwind_vs_headwind(self):
        # Construct 3 distinct working themes (each >=3 unique stocks) for BROAD TAILWIND
        parts = []
        for idx, thm in enumerate(["Software - Infrastructure", "Biotechnology", "Semiconductors"]):
            sub = _make_synthetic_bo_df(n_winners=4, n_losers=0)
            sub["symbol"] = [f"T{idx}_{j}" for j in range(len(sub))]
            sub["eff_group"] = thm
            sub["all_groups"] = thm
            parts.append(sub)
        df_bull = pd.concat(parts, ignore_index=True)

        fake_spy_dates = pd.date_range("2026-10-01", "2026-12-04", freq="B")
        with patch.object(bo_ft, "get_breakout_events_df", return_value=df_bull), \
             patch.object(bo_ft.ep_ft, "_get_spy_trading_dates", return_value=fake_spy_dates):
            bo_ft._BO_BRIEFING_CACHE.clear()
            st_bull = bo_ft.compute_breakout_state_briefing(bo_type="all")
            self.assertEqual(st_bull["gauge"]["tier"], "BROAD TAILWIND")
            self.assertEqual(st_bull["color"], "green")
            self.assertGreaterEqual(st_bull["gauge"]["score"], 62.0)
            self.assertEqual(len(st_bull["leading_groups"]), 3)

        df_bear = _make_synthetic_bo_df(n_winners=0, n_losers=10)
        with patch.object(bo_ft, "get_breakout_events_df", return_value=df_bear), \
             patch.object(bo_ft.ep_ft, "_get_spy_trading_dates", return_value=fake_spy_dates):
            bo_ft._BO_BRIEFING_CACHE.clear()
            st_bear = bo_ft.compute_breakout_state_briefing(bo_type="all")
            self.assertEqual(st_bear["gauge"]["tier"], "BROAD HEADWIND")
            self.assertEqual(st_bear["color"], "red")
            self.assertLess(st_bear["gauge"]["score"], 35.0)

    def test_filter_helpers_and_flask_routes(self):
        self.assertTrue(bo_ft.matches_bo_ft_filter("strong", True, 5.0, 90.0, "suggested", "BROAD HEADWIND"))
        self.assertFalse(bo_ft.matches_bo_ft_filter("strong", False, 5.0, 90.0, "suggested", "BROAD HEADWIND"))
        self.assertTrue(bo_ft.matches_bo_ft_filter("grinding", False, 4.5, 75.0, "suggested", "ROTATION / LEADERS"))
        self.assertFalse(bo_ft.matches_bo_ft_filter("avoid", True, 5.0, 90.0, "exclude_avoid", "BROAD TAILWIND"))
        self.assertTrue(bo_ft.matches_bo_ft_filter("neutral", True, 4.5, 80.0, "high_adr_leaders", "SELECTIVE / CHOP"))

        df = _make_synthetic_bo_df(n_winners=6, n_losers=4)
        fake_spy_dates = pd.date_range("2026-10-01", "2026-12-04", freq="B")
        client = ss.app.test_client()

        with patch.object(bo_ft, "get_breakout_events_df", return_value=df), \
             patch.object(bo_ft.ep_ft, "_get_spy_trading_dates", return_value=fake_spy_dates):
            bo_ft._BO_BRIEFING_CACHE.clear()

            r_meta = client.get("/api/follow_through/meta")
            self.assertEqual(r_meta.status_code, 200)
            m_data = r_meta.get_json()
            enabled_ids = {s["id"] for s in m_data["setups"] if s["enabled"]}
            self.assertTrue({"breakouts", "qm_breakout", "high_tight_flag", "flat_base"}.issubset(enabled_ids))
            self.assertTrue(len(m_data.get("breakout_rules", [])) >= 3)

            r_st = client.get("/api/follow_through/state?setup=breakouts")
            self.assertEqual(r_st.status_code, 200)
            st_data = r_st.get_json()
            self.assertIn("gauge", st_data)
            self.assertIn("leading_groups", st_data)
            self.assertIn("by_type", st_data)

            r_ft = client.get("/api/follow_through?setup=breakouts&window=35d")
            self.assertEqual(r_ft.status_code, 200)
            ft_data = r_ft.get_json()
            self.assertEqual(ft_data["setup"], "breakouts")
            self.assertEqual(ft_data["summary"]["eligible_count"], 10)
            self.assertEqual(ft_data["summary"]["passed_count"], 6)

            r_qm = client.get("/api/follow_through?setup=qm_breakout&rule=bo_fast_15a10d&window=35d")
            self.assertEqual(r_qm.status_code, 200)
            self.assertEqual(r_qm.get_json()["setup"], "qm_breakout")


if __name__ == "__main__":
    unittest.main()
