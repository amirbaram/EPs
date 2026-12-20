#!/usr/bin/env python3
"""tests/test_martin_luk_engine.py — Unit and Regression Tests for Martin Luk Engine & Watchlists."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import build_luk_watchlists
from luk import martin_luk_engine as luk_eng
import serve_watchlist


class TestMartinLukEngine(unittest.TestCase):
    """Test suite verifying mathematical logic and watchlist classification of Martin Luk engine."""

    def setUp(self):
        # Create a synthetic 80-bar daily dataframe for an ideal uptrending momentum stock
        dates = pd.date_range("2026-06-01", periods=80, freq="B")
        prices = np.linspace(100.0, 150.0, 80)
        # Add slight pullback in the last 4 bars
        prices[-4:] = [148.0, 146.5, 145.2, 145.0]

        highs = prices + 2.0
        lows = prices - 2.0
        opens = prices - 0.2
        closes = prices.copy()
        volumes = np.full(80, 2_000_000.0)
        # Pullback volume dry-up
        volumes[-4:] = [1_200_000.0, 1_000_000.0, 900_000.0, 800_000.0]

        self.bull_df = pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
            },
            index=dates,
        )

        # Synthetic downtrending stock
        dn_prices = np.linspace(100.0, 50.0, 80)
        # Weak counter-bounce last 3 bars
        dn_prices[-3:] = [51.0, 52.0, 52.2]
        self.bear_df = pd.DataFrame(
            {
                "open": dn_prices - 0.2,
                "high": dn_prices + 2.0,
                "low": dn_prices - 2.0,
                "close": dn_prices,
                "volume": np.full(80, 1_500_000.0),
            },
            index=dates,
        )

    def test_compute_indicators_structure(self):
        """Verifies all required moving averages, ATR, and dollar volume metrics are computed."""
        res = luk_eng.compute_indicators(self.bull_df)
        self.assertFalse(res.empty)
        for col in ["ema9", "ema21", "ema50", "ema150", "atr14", "dollar_volume", "med_dollar_vol20", "rvol20", "roc30", "roc90"]:
            self.assertIn(col, res.columns)
        self.assertGreater(res["med_dollar_vol20"].iloc[-1], 100_000_000.0)

    def test_bucket_classification_lead_lag_mediocre(self):
        """Verifies moving average alignment cleanly maps to LEAD, LAG, and MEDIOCRE."""
        bull_ind = luk_eng.compute_indicators(self.bull_df)
        self.assertEqual(luk_eng.classify_bucket(bull_ind.iloc[-10]), "LEAD")

        bear_ind = luk_eng.compute_indicators(self.bear_df)
        self.assertEqual(luk_eng.classify_bucket(bear_ind.iloc[-10]), "LAG")

        # Create tangled moving averages
        tangled_row = bull_ind.iloc[-1].copy()
        tangled_row["ema9"] = 100.0
        tangled_row["ema21"] = 105.0
        tangled_row["ema50"] = 102.0
        self.assertEqual(luk_eng.classify_bucket(tangled_row), "MEDIOCRE")

    def test_evaluate_consider_long_avwap_handshake(self):
        """Verifies detection of EMA 9/21 Pullback setup on a leading momentum stock."""
        bull_ind = luk_eng.compute_indicators(self.bull_df)
        setup = luk_eng.evaluate_consider_long(bull_ind)
        self.assertIsNotNone(setup)
        self.assertIn("Pullback", setup["setup_type"])
        self.assertGreater(setup["trigger_price"], setup["stop_price"])
        self.assertLessEqual(setup["risk_pct"], 5.0)
        self.assertGreater(setup["target_2r"], setup["trigger_price"])
        self.assertGreater(setup["target_5r"], setup["target_2r"])

    def test_evaluate_consider_short_weak_bounce(self):
        """Verifies detection of 50 MA / 21 EMA Pullback from Below or Breakdown setup."""
        bear_ind = luk_eng.compute_indicators(self.bear_df)
        setup = luk_eng.evaluate_consider_short(bear_ind)
        if setup is not None:
            self.assertTrue(
                "Pullback from Below" in setup["setup_type"] or "First Cross" in setup["setup_type"] or "Climax" in setup["setup_type"]
            )
            self.assertLess(setup["trigger_price"], setup["stop_price"])
            self.assertLessEqual(setup["risk_pct"], 5.5)

    def test_calculate_market_regime(self):
        """Verifies Market Regime Breadth Ratio calculation and regime thresholds."""
        # Strong Bull: 70 Leads, 10 Lags -> 87.5% Lead Ratio
        bull_reg = luk_eng.calculate_market_regime(70, 10)
        self.assertEqual(bull_reg["regime"], "STRONG_BULL")
        self.assertEqual(bull_reg["action"], "AGGRESSIVE_LONGS_ONLY")

        # Mixed / Rotational: 50 Leads, 50 Lags -> 50.0%
        mix_reg = luk_eng.calculate_market_regime(50, 50)
        self.assertEqual(mix_reg["regime"], "ROTATIONAL_MIXED")
        self.assertEqual(mix_reg["action"], "SELECTIVE_BOTH")

        # Bear Correction: 20 Leads, 80 Lags -> 20.0%
        bear_reg = luk_eng.calculate_market_regime(20, 80)
        self.assertEqual(bear_reg["regime"], "BEAR_CORRECTION")
        self.assertEqual(bear_reg["action"], "AGGRESSIVE_SHORTS_ONLY")

    def test_momentum_pool_update_and_pruning(self):
        """Verifies 15-20 day rolling momentum pool aging and pruning rules."""
        pool = {
            "ACTIVE_TICKER": {"first_added": "2026-11-01", "days_inactive": 5},
            "OLD_TICKER": {"first_added": "2026-10-01", "days_inactive": 20},
        }
        # ACTIVE_TICKER seen today as potent; NEW_TICKER discovered today; OLD_TICKER not seen
        updated = luk_eng.update_momentum_pool(
            existing_pool=pool,
            potent_syms=["ACTIVE_TICKER", "NEW_TICKER"],
            leader_syms=[],
            current_date="2026-11-26",
            max_inactive_sessions=20,
        )
        # ACTIVE_TICKER should reset to 0 days inactive
        self.assertEqual(updated["ACTIVE_TICKER"]["days_inactive"], 0)
        # NEW_TICKER should be added with 0 days inactive
        self.assertIn("NEW_TICKER", updated)
        self.assertEqual(updated["NEW_TICKER"]["days_inactive"], 0)
        # OLD_TICKER was at 20; now 21 > 20, so pruned
        self.assertNotIn("OLD_TICKER", updated)

    def test_build_watchlists_and_server_sync(self):
        """Verifies build_luk_watchlists outputs files and serve_watchlist synchronizes them."""
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            summary = build_luk_watchlists.run_luk_pipeline(max_symbols=20, target_dir=tmp_path)
            self.assertIn("counts", summary)
            self.assertIn("all_counts", summary)
            self.assertIn("market_regime", summary)

            # Verify curated and all files exist in tmp target dir
            self.assertTrue((tmp_path / "luk_consider_long.txt").exists())
            self.assertTrue((tmp_path / "luk_consider_short.txt").exists())
            self.assertTrue((tmp_path / "luk_potent.txt").exists())
            self.assertTrue((tmp_path / "luk_weekly_leaders.txt").exists())
            self.assertTrue((tmp_path / "luk_leading.txt").exists())
            self.assertTrue((tmp_path / "luk_mediocre.txt").exists())
            self.assertTrue((tmp_path / "luk_lagging.txt").exists())
            self.assertTrue((tmp_path / "luk_all_leading.txt").exists())
            self.assertTrue((tmp_path / "luk_all_mediocre.txt").exists())
            self.assertTrue((tmp_path / "luk_all_lagging.txt").exists())
            self.assertTrue((tmp_path / "luk_momentum_pool.json").exists())
            self.assertTrue((tmp_path / "luk_summary.json").exists())

        # Verify serve_watchlist synchronization against production watchlists
        sync_res = serve_watchlist.sync_martin_luk_watchlists(max_items=15)
        self.assertEqual(sync_res["status"], "ok")

    def test_momentum_pool_60d_liquidity_retention_and_idempotency(self):
        """Verifies 60-session lookback, same-day idempotency, liquidity retention, and user-pruned exclusion."""
        pool = {
            "NVDA_OLD_LEADER": {
                "first_added": "2026-09-15",
                "last_seen_date": "2026-10-08",
                "last_eval_date": "2026-12-03",
                "days_in_pool": 40,
                "days_inactive": 40,
                "dollar_vol_m": 15000.0,
            },
            "LOW_LIQ_INACTIVE": {
                "first_added": "2026-10-20",
                "last_seen_date": "2026-11-10",
                "last_eval_date": "2026-12-03",
                "days_in_pool": 20,
                "days_inactive": 15,
                "dollar_vol_m": 120.0,
            },
            "TOO_OLD": {
                "first_added": "2026-08-01",
                "last_seen_date": "2026-09-01",
                "last_eval_date": "2026-12-03",
                "days_in_pool": 61,
                "days_inactive": 60,
                "dollar_vol_m": 5000.0,
            },
        }
        # Next trading date: 2026-12-04
        updated = luk_eng.update_momentum_pool(
            existing_pool=pool,
            potent_syms=["NEW_POTENT", "PRUNED_SYM"],
            leader_syms=[],
            current_date="2026-12-04",
            max_inactive_sessions=60,
            max_pool_size=2,
            user_pruned={"PRUNED_SYM"},
            liquidity_map={"NEW_POTENT": 200.0, "NVDA_OLD_LEADER": 15000.0, "LOW_LIQ_INACTIVE": 120.0},
        )
        # TOO_OLD hits 61 > 60 and is pruned; PRUNED_SYM is excluded
        self.assertNotIn("TOO_OLD", updated)
        self.assertNotIn("PRUNED_SYM", updated)
        # max_pool_size=2 keeps today-active NEW_POTENT + higher-liquidity NVDA_OLD_LEADER
        self.assertEqual(set(updated.keys()), {"NEW_POTENT", "NVDA_OLD_LEADER"})
        self.assertEqual(updated["NVDA_OLD_LEADER"]["days_inactive"], 41)
        self.assertEqual(updated["NEW_POTENT"]["days_inactive"], 0)

        # Same-day re-run must be idempotent (no aging increment)
        rerun = luk_eng.update_momentum_pool(
            existing_pool=updated,
            potent_syms=["NEW_POTENT"],
            leader_syms=[],
            current_date="2026-12-04",
            max_inactive_sessions=60,
            max_pool_size=2,
            user_pruned={"PRUNED_SYM"},
            liquidity_map={"NEW_POTENT": 200.0, "NVDA_OLD_LEADER": 15000.0},
        )
        self.assertEqual(rerun["NVDA_OLD_LEADER"]["days_inactive"], 41)
        self.assertEqual(rerun["NVDA_OLD_LEADER"]["days_in_pool"], 41)
        self.assertEqual(rerun["NEW_POTENT"]["days_in_pool"], 1)

    def test_staging_accumulates_across_sessions_and_expires(self):
        """Verifies staging retains discoveries across N sessions, stays idempotent same-day, and expires at N."""
        results_by_sym = {
            "AMD": {"close": 450.0, "pct_change": 5.0, "roc30": -10.0, "roc90": 5.0, "atr_pct": 4.2, "dollar_vol_m": 4000.0, "bucket": "MEDIOCRE", "sector": "Semiconductors", "theme": "Semis"},
            "RGTI": {"close": 10.7, "pct_change": -11.2, "roc30": -7.0, "roc90": -19.0, "atr_pct": 9.6, "dollar_vol_m": 470.0, "bucket": "LAG", "sector": "Computer Hardware", "theme": "Quantum"},
            "OLD_DISC": {"close": 50.0, "pct_change": 0.5, "roc30": 1.0, "roc90": 2.0, "atr_pct": 3.0, "dollar_vol_m": 150.0, "bucket": "LEAD", "sector": "Tech", "theme": "AI"},
        }
        # Day 1: AMD and OLD_DISC (already at sessions_ago=9)
        day1 = luk_eng.update_staging_history(
            existing_staging=[
                {"symbol": "OLD_DISC", "scan_type": "POTENT", "discovered_date": "2026-11-18", "last_seen_date": "2026-11-18", "last_eval_date": "2026-12-02", "sessions_ago": 8}
            ],
            new_discoveries=[
                {"symbol": "AMD", "scan_type": "POTENT", "discovered_date": "2026-12-03", "last_seen_date": "2026-12-03", "sessions_ago": 0}
            ],
            results_by_sym=results_by_sym,
            current_date="2026-12-03",
            max_staging_sessions=10,
        )
        by_s1 = {r["symbol"]: r for r in day1}
        self.assertEqual(by_s1["AMD"]["sessions_ago"], 0)
        self.assertEqual(by_s1["OLD_DISC"]["sessions_ago"], 9)

        # Day 2: RGTI discovered; AMD stays in staging with sessions_ago=1; OLD_DISC reaches 10 and expires
        day2 = luk_eng.update_staging_history(
            existing_staging=day1,
            new_discoveries=[
                {"symbol": "RGTI", "scan_type": "POTENT", "discovered_date": "2026-12-04", "last_seen_date": "2026-12-04", "sessions_ago": 0}
            ],
            results_by_sym=results_by_sym,
            current_date="2026-12-04",
            max_staging_sessions=10,
        )
        by_s2 = {r["symbol"]: r for r in day2}
        self.assertIn("AMD", by_s2)
        self.assertEqual(by_s2["AMD"]["sessions_ago"], 1)
        self.assertIn("RGTI", by_s2)
        self.assertEqual(by_s2["RGTI"]["sessions_ago"], 0)
        self.assertNotIn("OLD_DISC", by_s2)

        # Same-day Day 2 rerun is idempotent
        day2_rerun = luk_eng.update_staging_history(
            existing_staging=day2,
            new_discoveries=[],
            results_by_sym=results_by_sym,
            current_date="2026-12-04",
            max_staging_sessions=10,
        )
        self.assertEqual({r["symbol"]: r["sessions_ago"] for r in day2_rerun}, {"RGTI": 0, "AMD": 1})

        # User-pruned symbol is stripped from staging
        day2_pruned = luk_eng.update_staging_history(
            existing_staging=day2,
            new_discoveries=[],
            results_by_sym=results_by_sym,
            current_date="2026-12-04",
            user_pruned={"RGTI"},
            max_staging_sessions=10,
        )
        self.assertEqual([r["symbol"] for r in day2_pruned], ["AMD"])

    def test_pipeline_auto_rolls_potent_into_curated_buckets(self):
        """Verifies run_luk_pipeline auto-rolls Potent and Weekly Leaders into the curated pool and buckets."""
        import tempfile

        def _read_syms(path: Path) -> set[str]:
            return {
                line.strip().split(":")[-1].upper()
                for line in path.read_text().splitlines()
                if line.strip() and not line.startswith("#")
            }

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            summary = build_luk_watchlists.run_luk_pipeline(max_symbols=20, target_dir=tmp_path)
            self.assertEqual(summary.get("pool_lookback_sessions"), 60)
            self.assertEqual(summary.get("staging_lookback_sessions"), 10)

            pool = json.loads((tmp_path / "luk_momentum_pool.json").read_text())
            disc_syms = _read_syms(tmp_path / "luk_potent.txt") | _read_syms(tmp_path / "luk_weekly_leaders.txt")
            bucket_syms = (
                _read_syms(tmp_path / "luk_leading.txt")
                | _read_syms(tmp_path / "luk_mediocre.txt")
                | _read_syms(tmp_path / "luk_lagging.txt")
            )
            for sym in disc_syms:
                self.assertIn(sym, pool)
                self.assertIn(sym, bucket_syms)

    def test_potent_scan_strict_6pct_bullish_and_rejects_small_or_red_moves(self):
        """Potent scan requires >= +6%, ATR% >= 3.5%, close_pos >= 0.50, RVOL >= 1.25, and Close > EMA21."""
        base = pd.Series({
            "close": 25.0,
            "dollar_volume": 150_000_000.0,
            "med_dollar_vol20": 150_000_000.0,
            "ema21": 22.0,
            "pct_change": 6.5,
            "atr_pct": 4.5,
            "atr14": 1.1,
            "bar_range": 1.5,
            "close_pos": 0.75,
            "rvol20": 1.6,
        })
        self.assertTrue(luk_eng.check_potent_scan(base))

        # +2.5% move even with ATR% >= 3.5% must be rejected
        small_move = base.copy()
        small_move["pct_change"] = 2.5
        self.assertFalse(luk_eng.check_potent_scan(small_move))

        # -11% wide-range red bar (1.7x ATR) must be rejected
        red_wide = base.copy()
        red_wide["pct_change"] = -11.0
        red_wide["bar_range"] = 1.9
        red_wide["close_pos"] = 0.15
        self.assertFalse(luk_eng.check_potent_scan(red_wide))

        # +7% intraday fade (close_pos = 0.25) must be rejected
        fade = base.copy()
        fade["pct_change"] = 7.0
        fade["close_pos"] = 0.25
        self.assertFalse(luk_eng.check_potent_scan(fade))

        # Low relative volume (rvol = 0.8) must be rejected
        low_rvol = base.copy()
        low_rvol["rvol20"] = 0.8
        self.assertFalse(luk_eng.check_potent_scan(low_rvol))

    def test_weekly_leader_scan_strict_momentum_and_atr(self):
        """Weekly Leader requires ATR% >= 2.5% and strong 30D (>= 25%) or 90D (>= 40%) momentum."""
        leader = pd.Series({
            "close": 60.0,
            "med_dollar_vol20": 200_000_000.0,
            "atr_pct": 3.5,
            "roc30": 28.0,
            "roc90": 35.0,
            "ema50": 50.0,
            "ema150": 44.0,
            "dist_high60": 5.0,
        })
        self.assertTrue(luk_eng.check_weekly_leader_scan(leader))

        # Slow utility (roc30 = 15%, atr_pct = 1.6%) must be rejected
        slow_util = leader.copy()
        slow_util["roc30"] = 15.0
        slow_util["atr_pct"] = 1.6
        self.assertFalse(luk_eng.check_weekly_leader_scan(slow_util))

    def test_etf_exclusion_in_luk_pipeline(self):
        """ETFs and crypto pairs are excluded so Luk lists track individual stocks only."""
        for etf in ("SPY", "XBI", "XLU", "BUG", "RSP", "VXX", "BTC-USD"):
            self.assertTrue(build_luk_watchlists.is_excluded_instrument(etf), f"{etf} should be excluded")
        for stk in ("NVDA", "AMD", "RGTI", "BRK-B"):
            self.assertFalse(build_luk_watchlists.is_excluded_instrument(stk), f"{stk} should be included")

    def test_chronological_seed_replay_over_time(self):
        """Chronological replay captures a +7% Potent breakout 35 days ago that later rolled to LAG, and drops +2% movers."""
        dates = pd.date_range("2026-06-01", periods=100, freq="B")
        date_strs = [str(d)[:10] for d in dates]

        # Stock A: uptrend into bar 65, +7.5% high-volume breakout on bar 65 (35d ago), then rolls over into Stage 4 downtrend
        closes_a = np.concatenate([
            np.linspace(40.0, 50.0, 65),
            np.array([53.8]),  # +7.6% breakout
            np.linspace(53.0, 32.0, 34),
        ])
        vols_a = np.full(100, 3_000_000.0)
        vols_a[65] = 8_000_000.0  # strong RVOL spike
        highs_a = closes_a * 1.025
        lows_a = closes_a * 0.975
        highs_a[65] = closes_a[65] * 1.005
        lows_a[65] = closes_a[65] * 0.93
        df_a = pd.DataFrame(
            {"open": closes_a * 0.99, "high": highs_a, "low": lows_a, "close": closes_a, "volume": vols_a},
            index=dates,
        )

        # Stock B: dull +1.5%..+2.0% grind, never hits +6% or 25% 30D / 40% 90D
        closes_b = np.linspace(50.0, 56.0, 100)
        df_b = pd.DataFrame(
            {
                "open": closes_b * 0.995,
                "high": closes_b * 1.01,
                "low": closes_b * 0.99,
                "close": closes_b,
                "volume": np.full(100, 3_000_000.0),
            },
            index=dates,
        )

        bars_map = {"POTENT_TO_LAG": df_a, "SLOW_GRIND": df_b}
        pool = luk_eng.seed_momentum_pool_from_history(
            symbols=["POTENT_TO_LAG", "SLOW_GRIND"],
            load_bars_fn=lambda s: bars_map.get(s),
            lookback_sessions=60,
            latest_date=date_strs[-1],
            trading_dates=date_strs[-60:],
            min_atr_pct=2.0,
        )
        self.assertIn("POTENT_TO_LAG", pool)
        self.assertNotIn("SLOW_GRIND", pool)
        self.assertEqual(pool["POTENT_TO_LAG"]["first_added"], date_strs[65])
        self.assertEqual(pool["POTENT_TO_LAG"]["days_inactive"], 34)

    def test_apply_intraday_bar_append_and_replace(self):
        """apply_intraday_bar appends newer dates, replaces same date, and ignores stale dates."""
        last_dt = str(self.bull_df.index[-1])[:10]
        prev_dt = str(self.bull_df.index[-2])[:10]
        next_dt = str(self.bull_df.index[-1] + pd.offsets.BDay(1))[:10]

        # Older date -> unchanged
        unchanged = luk_eng.apply_intraday_bar(
            self.bull_df,
            {"date": prev_dt, "open": 999.0, "high": 999.0, "low": 999.0, "close": 999.0, "volume": 100.0},
        )
        self.assertEqual(len(unchanged), len(self.bull_df))
        self.assertAlmostEqual(float(unchanged["close"].iloc[-2]), float(self.bull_df["close"].iloc[-2]))

        # Same date -> replaced
        replaced = luk_eng.apply_intraday_bar(
            self.bull_df,
            {"date": last_dt, "open": 145.5, "high": 149.0, "low": 145.0, "close": 148.25, "volume": 5_000_000.0},
        )
        self.assertEqual(len(replaced), len(self.bull_df))
        self.assertAlmostEqual(float(replaced["close"].iloc[-1]), 148.25)
        self.assertAlmostEqual(float(replaced["volume"].iloc[-1]), 5_000_000.0)

        # Newer date -> appended
        appended = luk_eng.apply_intraday_bar(
            self.bull_df,
            {"date": next_dt, "open": 146.0, "high": 150.0, "low": 145.5, "close": 149.5, "volume": 4_200_000.0},
        )
        self.assertEqual(len(appended), len(self.bull_df) + 1)
        self.assertEqual(str(appended.index[-1])[:10], next_dt)
        self.assertAlmostEqual(float(appended["close"].iloc[-1]), 149.5)

    def test_ma_proximity_within_0_1_atr(self):
        """Verifies compute_ma_and_gap_proximity flags MAs within 0.10x ATR and excludes distant MAs."""
        ind = luk_eng.compute_indicators(self.bull_df).copy()
        ema21_val = float(ind["ema21"].iloc[-1])
        atr_val = float(ind["atr14"].iloc[-1])
        # Place latest close at 0.05x ATR above EMA21 (and ~0.5x+ ATR from EMA50)
        ind.iloc[-1, ind.columns.get_loc("close")] = ema21_val + 0.05 * atr_val
        prox = luk_eng.compute_ma_and_gap_proximity(ind, max_atr_dist=0.10)
        near_names = [m["name"] for m in prox["near_mas"]]
        self.assertIn("EMA21", near_names)
        self.assertNotIn("EMA50", near_names)
        self.assertLessEqual(prox["ma_levels"]["EMA21"]["dist_atr"], 0.10)

    def test_detect_unfilled_gaps_and_filled_gap_exclusion(self):
        """Detects unfilled gap-up & gap-down levels, excludes completely filled gaps, and flags <= 0.10x ATR proximity."""
        dates = pd.date_range("2026-06-01", periods=40, freq="B")
        closes = np.full(40, 100.0)
        highs = np.full(40, 101.0)
        lows = np.full(40, 99.0)
        opens = np.full(40, 100.0)
        vols = np.full(40, 2_000_000.0)

        # Bar 10: Gap Up from 101 -> 105, completely filled on bar 15 (low drops to 100)
        opens[10], highs[10], lows[10], closes[10] = 105.0, 107.0, 105.0, 106.0
        for j in range(11, 15):
            opens[j], highs[j], lows[j], closes[j] = 106.0, 107.0, 105.5, 106.0
        opens[15], highs[15], lows[15], closes[15] = 102.0, 103.0, 100.0, 101.0

        # Bar 25: Unfilled Gap Up (bar 24 high = 101, bar 25 low = 106, subsequent bars stay >= 102.5)
        opens[25], highs[25], lows[25], closes[25] = 106.5, 108.5, 106.0, 108.0
        for j in range(26, 35):
            opens[j], highs[j], lows[j], closes[j] = 108.0, 109.0, 107.0, 108.0

        # Bar 35: Unfilled Gap Down (bar 34 low = 107, bar 35 high = 104.5, low = 102.5 > 101 so bar 25 gap up stays unfilled)
        opens[35], highs[35], lows[35], closes[35] = 104.0, 104.5, 102.5, 103.0
        for j in range(36, 39):
            opens[j], highs[j], lows[j], closes[j] = 103.0, 103.8, 102.5, 103.2

        # Latest bar 39: trades right at 104.55 (~0.02x ATR from Gap Dn Btm 104.50)
        opens[39], highs[39], lows[39], closes[39] = 103.5, 104.7, 103.3, 104.55

        df_gap = pd.DataFrame(
            {"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols},
            index=dates,
        )
        ind = luk_eng.compute_indicators(df_gap)
        gaps = luk_eng.detect_unfilled_gaps(ind, lookback_bars=40)
        gap_dates = {g["gap_date"]: g for g in gaps}
        self.assertNotIn(str(dates[10])[:10], gap_dates)
        self.assertIn(str(dates[25])[:10], gap_dates)
        self.assertIn(str(dates[35])[:10], gap_dates)
        self.assertEqual(gap_dates[str(dates[25])[:10]]["state"], "support")
        self.assertEqual(gap_dates[str(dates[35])[:10]]["state"], "resistance")

        prox = luk_eng.compute_ma_and_gap_proximity(ind, max_atr_dist=0.10, lookback_gap_bars=40)
        self.assertIsNotNone(prox["nearest_gap"])
        self.assertLessEqual(prox["nearest_gap_dist_atr"], 0.10)
        self.assertGreater(len(prox["near_gaps"]), 0)
        self.assertIn("resistance", prox["nearest_gap_by_state"])
        self.assertIn("support", prox["nearest_gap_by_state"])

    def test_drendel_gap_three_states_and_orka_gmab_parity(self):
        """Verifies 3-state Drendel gap creation, close-only shrink/deletion, and ORKA/GMAB parity."""
        # 1) GMAB sequence (Nov 18 -> Dec 4, plus 15 baseline prior bars for ATR14)
        gmab_pre_dates = pd.bdate_range("2026-10-28", periods=15)
        gmab_pre = [(51.0, 52.0, 50.0, 51.0, 3_000_000.0)] * 15
        gmab_rows = [
            ("2026-11-18", 51.60, 52.26, 50.89, 50.97, 2_956_800.0),
            ("2026-11-19", 51.54, 52.40, 50.94, 51.35, 4_350_400.0),
            ("2026-11-20", 51.57, 51.72, 50.24, 50.60, 2_898_500.0),
            ("2026-11-23", 51.52, 53.42, 51.28, 53.17, 3_607_200.0),
            ("2026-11-24", 53.78, 56.945, 53.57, 56.57, 5_531_400.0),
            ("2026-11-25", 56.05, 57.015, 54.91, 56.80, 2_693_000.0),
            ("2026-11-27", 57.00, 57.925, 56.98, 57.75, 1_593_600.0),
            ("2026-11-30", 57.84, 57.98, 56.33, 57.89, 3_886_400.0),
            ("2026-12-01", 57.47, 58.04, 57.00, 57.21, 2_314_800.0),
            ("2026-12-02", 57.905, 59.578, 57.825, 58.90, 3_171_400.0),
            ("2026-12-03", 59.53, 61.13, 59.21, 59.94, 4_567_500.0),
            ("2026-12-04", 59.62, 61.055, 50.80, 56.87, 12_986_309.0),
        ]
        gmab_idx = list(gmab_pre_dates) + [pd.Timestamp(r[0]) for r in gmab_rows]
        gmab_vals = gmab_pre + [r[1:] for r in gmab_rows]
        df_gmab = pd.DataFrame(gmab_vals, columns=["open", "high", "low", "close", "volume"], index=gmab_idx)
        ind_gmab = luk_eng.compute_indicators(df_gmab)
        gmab_prox = luk_eng.compute_ma_and_gap_proximity(ind_gmab, max_atr_dist=0.10, lookback_gap_bars=120)

        gmab_by_date = {g["day2_date"]: g for g in gmab_prox["active_gaps"]}
        for d_str in ("2026-11-23", "2026-11-24", "2026-11-27"):
            self.assertIn(d_str, gmab_by_date)
            self.assertEqual(gmab_by_date[d_str]["state"], "support")
            self.assertEqual(gmab_by_date[d_str]["role"], "Support")
        self.assertAlmostEqual(gmab_by_date["2026-11-23"]["bottom"], 50.60, places=2)
        self.assertAlmostEqual(gmab_by_date["2026-11-23"]["top"], 51.28, places=2)
        self.assertAlmostEqual(gmab_by_date["2026-11-24"]["bottom"], 53.17, places=2)
        self.assertAlmostEqual(gmab_by_date["2026-11-24"]["top"], 53.57, places=2)
        self.assertAlmostEqual(gmab_by_date["2026-11-27"]["bottom"], 56.80, places=2)
        self.assertAlmostEqual(gmab_by_date["2026-11-27"]["top"], 56.87, places=2)
        self.assertEqual(gmab_prox["nearest_gap_dist_atr"], 0.0)
        self.assertTrue(gmab_prox["nearest_gap"]["inside_zone"])
        self.assertIn("support", gmab_prox["nearest_gap_by_state"])

        # 2) ORKA sequence (Aug 19-20 resistance gap + Nov 18 -> Dec 4)
        orka_rows = [
            ("2026-08-19", 109.50, 111.00, 109.69, 109.69, 800_000.0),
            ("2026-08-20", 109.20, 109.01, 107.00, 108.50, 900_000.0),
            # 12 intermediate bars trading below 109.69 (touching into resistance gap cleanly up to 109.55 close)
            ("2026-09-01", 106.00, 109.20, 105.00, 109.10, 700_000.0),
            ("2026-09-02", 109.00, 109.58, 108.00, 109.55, 700_000.0),
            ("2026-09-03", 108.00, 109.00, 106.00, 107.00, 700_000.0),
            ("2026-09-04", 107.00, 108.00, 104.00, 105.00, 700_000.0),
            ("2026-09-08", 105.00, 106.00, 102.00, 103.00, 700_000.0),
            ("2026-09-09", 103.00, 104.00, 100.00, 101.00, 700_000.0),
            ("2026-09-10", 101.00, 102.00, 98.00, 99.00, 700_000.0),
            ("2026-09-11", 99.00, 100.00, 96.00, 97.00, 700_000.0),
            ("2026-11-18", 96.31, 99.32, 95.07, 95.74, 521_800.0),
            ("2026-11-19", 96.70, 101.94, 96.11, 97.57, 927_100.0),
            ("2026-11-20", 95.86, 97.24, 93.30, 95.81, 1_977_000.0),
            ("2026-11-23", 98.98, 101.10, 97.61, 98.65, 1_023_300.0),
            ("2026-11-24", 99.29, 106.64, 99.25, 104.63, 1_874_300.0),
            ("2026-11-25", 104.56, 106.55, 100.11, 106.01, 736_100.0),
            ("2026-11-27", 106.90, 110.36, 106.49, 109.55, 367_300.0),
            ("2026-11-30", 111.09, 111.88, 105.45, 107.00, 1_095_300.0),
            ("2026-12-01", 107.03, 110.16, 104.22, 104.50, 1_091_200.0),
            ("2026-12-02", 104.72, 108.75, 103.80, 107.17, 1_895_200.0),
            ("2026-12-03", 108.07, 109.47, 103.99, 104.77, 846_200.0),
            ("2026-12-04", 105.41, 108.14, 104.87, 105.09, 970_555.0),
        ]
        df_orka = pd.DataFrame(
            [r[1:] for r in orka_rows],
            columns=["open", "high", "low", "close", "volume"],
            index=[pd.Timestamp(r[0]) for r in orka_rows],
        )
        ind_orka = luk_eng.compute_indicators(df_orka)
        orka_prox = luk_eng.compute_ma_and_gap_proximity(ind_orka, max_atr_dist=0.10, lookback_gap_bars=120)
        orka_by_date = {g["day2_date"]: g for g in orka_prox["active_gaps"]}
        self.assertEqual(orka_by_date["2026-08-20"]["state"], "resistance")
        self.assertAlmostEqual(orka_by_date["2026-08-20"]["bottom"], 109.55, places=2)
        self.assertAlmostEqual(orka_by_date["2026-08-20"]["top"], 109.69, places=2)
        self.assertEqual(orka_by_date["2026-11-19"]["state"], "support")
        self.assertAlmostEqual(orka_by_date["2026-11-19"]["bottom"], 95.74, places=2)
        self.assertAlmostEqual(orka_by_date["2026-11-19"]["top"], 95.81, places=2)
        for u_date in ("2026-11-23", "2026-11-24", "2026-12-04"):
            self.assertEqual(orka_by_date[u_date]["state"], "untested")
        self.assertIn("support", orka_prox["nearest_gap_by_state"])
        self.assertIn("resistance", orka_prox["nearest_gap_by_state"])
        self.assertIn("untested", orka_prox["nearest_gap_by_state"])

        # 3) Close-only deletion vs intraday wick preservation
        base_dates = pd.bdate_range("2026-01-01", periods=5)
        df_wick = pd.DataFrame(
            {
                "open":  [10.0, 12.0, 12.5, 11.0, 11.2],
                "high":  [10.2, 12.8, 12.8, 12.4, 11.8],
                "low":   [9.8,  11.5, 12.0, 10.0, 10.5],  # bar 3 wicks down to Day 1 close (10.0), closes at 10.5 > 10.0
                "close": [10.0, 12.5, 12.4, 10.5, 11.5],
                "volume": [1e6] * 5,
            },
            index=base_dates,
        )
        wick_gaps = luk_eng.detect_unfilled_gaps(df_wick)
        self.assertEqual(len(wick_gaps), 1)
        self.assertEqual(wick_gaps[0]["state"], "support")

        df_close_del = df_wick.copy()
        df_close_del.iloc[4, df_close_del.columns.get_loc("close")] = 10.0  # Close == Day 1 Close deletes Gap Up
        self.assertEqual(luk_eng.detect_unfilled_gaps(df_close_del), [])

    def test_hvc_style_projected_rvol_intraday_vs_eod(self):
        """Verifies intraday RVOL projects via session_volume_fraction while EOD uses raw volume."""
        import datetime as dt

        dates = pd.date_range("2026-06-01", periods=65, freq="B")
        closes = np.linspace(50.0, 60.0, 65)
        vols = np.full(65, 2_000_000.0)
        # Today (bar 64): already traded 1_000_000 (0.50x raw of 2M avg)
        vols[-1] = 1_000_000.0
        df = pd.DataFrame(
            {"open": closes - 0.5, "high": closes + 1.0, "low": closes - 1.0, "close": closes, "volume": vols},
            index=dates,
        )

        eod = luk_eng.compute_hvc_style_rvol(df, now_et=None, is_intraday=False)
        self.assertAlmostEqual(eod["raw_rvol"], 0.50, places=2)
        self.assertAlmostEqual(eod["proj_rvol"], 0.50, places=2)
        self.assertEqual(eod["vol_pace_frac"], 1.0)

        # At 10:30 ET (60 mins into RTH), calibrated breakout curve fraction is ~0.215 -> proj_rvol > 2.0x
        morning_et = dt.datetime(2026, 8, 28, 10, 30)
        intraday = luk_eng.compute_hvc_style_rvol(df, now_et=morning_et, is_intraday=True)
        self.assertAlmostEqual(intraday["raw_rvol"], 0.50, places=2)
        self.assertGreater(intraday["proj_rvol"], 2.0)
        self.assertLess(intraday["vol_pace_frac"], 0.30)

    def test_serve_luk_strong_rvol_and_intraday_endpoints(self):
        """Verifies 8792 intraday status, strong_rvol, MA/Gap proximity payloads, and UI controls."""
        import serve_luk

        client = serve_luk.app.test_client()

        r_st = client.get("/api/intraday/status")
        self.assertEqual(r_st.status_code, 200)
        st = r_st.get_json()
        self.assertIn("active", st)
        self.assertIn("cooldown_s", st)

        r_lead = client.get("/api/watchlist/leading?intraday=0")
        self.assertEqual(r_lead.status_code, 200)
        lead_d = r_lead.get_json()
        self.assertIn("rows", lead_d)
        if lead_d["rows"]:
            row0 = lead_d["rows"][0]
            self.assertIn("proj_rvol", row0)
            self.assertIn("ma_levels", row0)
            self.assertIn("nearest_ma_dist_atr", row0)
            self.assertIn("nearest_gap_dist_atr", row0)

        r_rvol = client.get("/api/watchlist/strong_rvol?intraday=0&min_rvol=1.5")
        self.assertEqual(r_rvol.status_code, 200)
        rvol_d = r_rvol.get_json()
        self.assertEqual(rvol_d["category"], "strong_rvol")
        projs = [float(r["proj_rvol"]) for r in rvol_d.get("rows", [])]
        for p in projs:
            self.assertGreaterEqual(p, 1.5)
        self.assertEqual(projs, sorted(projs, reverse=True))

        r_bars = client.get("/api/bars/AAPL?intraday=0")
        self.assertEqual(r_bars.status_code, 200)
        bars_d = r_bars.get_json()
        self.assertIn("active_gaps", bars_d)
        self.assertIn("nearest_gap_by_state", bars_d)
        self.assertIn("proj_rvol", bars_d)
        bars_list = bars_d.get("bars", [])
        self.assertGreater(len(bars_list), 120)
        bar_dates = [b["date"] for b in bars_list]
        self.assertEqual(len(bar_dates), len(set(bar_dates)))
        self.assertEqual(bar_dates, sorted(bar_dates))
        if bars_d["active_gaps"]:
            g0 = bars_d["active_gaps"][0]
            for k in ("state", "bottom", "top", "day1_date"):
                self.assertIn(k, g0)

        r_html = client.get("/")
        self.assertEqual(r_html.status_code, 200)
        html = r_html.get_data(as_text=True)
        for token in (
            "pullIntraday",
            "proxSelect",
            "maxAtrDistInput",
            "minRvolInput",
            "strong_rvol",
            "Support Gap",
            "Resistance Gap",
            "Unfilled Gap",
            "gap_support",
            "gap_resistance",
            "gap_unfilled",
            "lightweight-charts",
            "LightweightCharts.createChart",
            "DrendelGapPrimitive",
            "getVisibleLogicalRange",
            "setVisibleLogicalRange",
            "rightOffset",
            "resetChartZoom",
        ):
            self.assertIn(token, html)
        self.assertIn('const pullScope = "all_buckets";', html)

    def test_intraday_pull_all_buckets_and_missing_symbol_cooldown(self):
        """Pulling within cooldown skips cached symbols, fetches only missing symbols, and merges them."""
        from pathlib import Path
        import tempfile
        from unittest import mock
        import serve_luk
        import hvc_screener

        client = serve_luk.app.test_client()
        html = client.get("/").get_data(as_text=True)
        self.assertIn('const pullScope = "all_buckets";', html)

        saved_state = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in serve_luk._INTRADAY_STATE.items()
        }
        saved_snap = serve_luk.INTRADAY_SNAPSHOT_FILE
        batch_calls: list[list[str]] = []

        def _fake_download(yf_list, **kwargs):
            batch_calls.append(list(yf_list))
            idx = pd.to_datetime(["2026-12-04", "2026-12-07"])
            out = {}
            for s in yf_list:
                px = 100.0 if s == "AAPL" else 10.0
                out[s] = pd.DataFrame(
                    {
                        "open": [px, px + 0.5],
                        "high": [px + 1.0, px + 1.2],
                        "low": [px - 1.0, px - 0.5],
                        "close": [px, px + 1.0],
                        "volume": [1_000_000.0, 2_000_000.0],
                    },
                    index=idx,
                )
            return out

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                serve_luk.INTRADAY_SNAPSHOT_FILE = Path(tmpdir) / "snap.json"
                serve_luk._INTRADAY_STATE.update({
                    "epoch": 0,
                    "bars": {},
                    "fetched_at_ts": 0.0,
                    "fetched_at_et": "",
                    "requested_count": 0,
                    "fetched_count": 0,
                    "scope": "none",
                    "bar_date": "",
                })
                with mock.patch.object(hvc_screener, "_download_yf_batches", side_effect=_fake_download):
                    r1 = serve_luk._fetch_intraday_for_symbols(["AAPL"], scope_label="leading", force=False)
                    self.assertFalse(r1["cooldown_hit"])
                    self.assertEqual(batch_calls, [["AAPL"]])
                    self.assertIn("AAPL", serve_luk._INTRADAY_STATE["bars"])

                    r2 = serve_luk._fetch_intraday_for_symbols(["AAPL"], scope_label="leading", force=False)
                    self.assertTrue(r2["cooldown_hit"])
                    self.assertEqual(len(batch_calls), 1)

                    r3 = serve_luk._fetch_intraday_for_symbols(["AAPL", "QBTS"], scope_label="all_buckets", force=False)
                    self.assertFalse(r3["cooldown_hit"])
                    self.assertEqual(batch_calls[-1], ["QBTS"])
                    self.assertEqual(r3["requested_count"], 2)
                    self.assertEqual(r3["total_cached"], 2)
                    self.assertIn("AAPL", serve_luk._INTRADAY_STATE["bars"])
                    self.assertIn("QBTS", serve_luk._INTRADAY_STATE["bars"])
        finally:
            serve_luk.INTRADAY_SNAPSHOT_FILE = saved_snap
            serve_luk._INTRADAY_STATE.update(saved_state)
            serve_luk._ROW_EVAL_CACHE.clear()

    def test_row_eval_cache_invalidates_on_datastore_mtime_change(self):
        """_evaluate_symbol_live invalidates cached rows automatically when the parquet mtime advances."""
        import os
        import tempfile
        from unittest import mock
        import datastore
        import serve_luk

        saved_state = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in serve_luk._INTRADAY_STATE.items()
        }
        saved_snap = serve_luk.INTRADAY_SNAPSHOT_FILE
        saved_mkt_cache = serve_luk._LATEST_MARKET_DATE_CACHE

        try:
            serve_luk._ROW_EVAL_CACHE.clear()
            with tempfile.TemporaryDirectory() as tmpdir:
                bar_file = Path(tmpdir) / f"TESTSYM{datastore.EXT}"
                df1 = self.bull_df.copy()
                datastore._write(df1, bar_file)
                mtime1 = bar_file.stat().st_mtime

                with mock.patch.object(datastore, "bar_path", return_value=bar_file):
                    row1 = serve_luk._evaluate_symbol_live("TESTSYM", use_intraday=False)
                    self.assertIsNotNone(row1)
                    self.assertEqual(row1["bar_date"], str(df1.index[-1])[:10])
                    self.assertAlmostEqual(row1["close"], round(float(df1["close"].iloc[-1]), 2), places=2)

                    next_dt = df1.index[-1] + pd.offsets.BDay(1)
                    new_row = pd.DataFrame(
                        {"open": [155.0], "high": [162.0], "low": [154.0], "close": [160.25], "volume": [2_500_000.0]},
                        index=[next_dt],
                    )
                    df2 = pd.concat([df1, new_row])
                    datastore._write(df2, bar_file)
                    os.utime(bar_file, (mtime1 + 5.0, mtime1 + 5.0))

                    row2 = serve_luk._evaluate_symbol_live("TESTSYM", use_intraday=False)
                    self.assertIsNotNone(row2)
                    self.assertEqual(row2["bar_date"], str(next_dt)[:10])
                    self.assertAlmostEqual(row2["close"], 160.25, places=2)
        finally:
            serve_luk.INTRADAY_SNAPSHOT_FILE = saved_snap
            serve_luk._INTRADAY_STATE.update(saved_state)
            serve_luk._LATEST_MARKET_DATE_CACHE = saved_mkt_cache
            serve_luk._ROW_EVAL_CACHE.clear()

    def test_stale_intraday_snapshot_auto_expires(self):
        """Stale intraday snapshots auto-expire when EOD advances or same-day EOD supersedes them."""
        import tempfile
        import time
        from unittest import mock
        import serve_luk

        saved_state = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in serve_luk._INTRADAY_STATE.items()
        }
        saved_snap = serve_luk.INTRADAY_SNAPSHOT_FILE
        saved_mkt_cache = serve_luk._LATEST_MARKET_DATE_CACHE
        client = serve_luk.app.test_client()

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                snap_file = Path(tmpdir) / "luk_intraday_snapshot.json"
                serve_luk.INTRADAY_SNAPSHOT_FILE = snap_file

                # 1) Newer market date in datastore supersedes older intraday snapshot
                now_ts = time.time()
                snap_file.write_text('{"bar_date": "2026-12-07"}')
                serve_luk._INTRADAY_STATE.update({
                    "epoch": 5,
                    "bars": {"ARM": {"date": "2026-12-07", "close": 154.41}},
                    "fetched_at_ts": now_ts,
                    "fetched_at_et": "2026-12-07 13:51 ET",
                    "requested_count": 1,
                    "fetched_count": 1,
                    "scope": "all_buckets",
                    "bar_date": "2026-12-07",
                })
                with mock.patch.object(serve_luk, "_latest_datastore_market_date", return_value=("2026-12-11", now_ts)):
                    resp = client.get("/api/intraday/status")
                    self.assertEqual(resp.status_code, 200)
                    st = resp.get_json()
                    self.assertFalse(st["active"])
                    self.assertEqual(serve_luk._INTRADAY_STATE["bars"], {})
                    self.assertFalse(snap_file.exists())

                # 2) Same-day EOD parquet written after intraday pull supersedes intraday snapshot
                snap_file.write_text('{"bar_date": "2026-12-11"}')
                serve_luk._INTRADAY_STATE.update({
                    "epoch": 6,
                    "bars": {"ARM": {"date": "2026-12-11", "close": 154.41}},
                    "fetched_at_ts": now_ts - 600.0,
                    "fetched_at_et": "2026-12-11 13:51 ET",
                    "requested_count": 1,
                    "fetched_count": 1,
                    "scope": "all_buckets",
                    "bar_date": "2026-12-11",
                })
                with mock.patch.object(serve_luk, "_latest_datastore_market_date", return_value=("2026-12-11", now_ts - 60.0)):
                    resp2 = client.get("/api/intraday/status")
                    self.assertEqual(resp2.status_code, 200)
                    st2 = resp2.get_json()
                    self.assertFalse(st2["active"])
                    self.assertEqual(serve_luk._INTRADAY_STATE["bars"], {})
                    self.assertFalse(snap_file.exists())
        finally:
            serve_luk.INTRADAY_SNAPSHOT_FILE = saved_snap
            serve_luk._INTRADAY_STATE.update(saved_state)
            serve_luk._LATEST_MARKET_DATE_CACHE = saved_mkt_cache
            serve_luk._ROW_EVAL_CACHE.clear()

    def test_same_day_eod_beats_older_intraday_bar(self):
        """Same-day intraday bar applies only when fetched at or after the local datastore file mtime."""
        import tempfile
        from unittest import mock
        import datastore
        import serve_luk

        saved_state = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in serve_luk._INTRADAY_STATE.items()
        }
        saved_snap = serve_luk.INTRADAY_SNAPSHOT_FILE

        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                bar_file = Path(tmpdir) / f"TESTSYM{datastore.EXT}"
                dates = pd.bdate_range(end="2026-12-11", periods=60)
                df = pd.DataFrame(
                    {
                        "open": np.full(60, 152.82),
                        "high": np.full(60, 158.57),
                        "low": np.full(60, 148.69),
                        "close": np.full(60, 156.95),
                        "volume": np.full(60, 3_820_500.0),
                    },
                    index=dates,
                )
                datastore._write(df, bar_file)
                file_mtime = bar_file.stat().st_mtime

                serve_luk._INTRADAY_STATE.update({
                    "epoch": 7,
                    "bars": {
                        "TESTSYM": {
                            "date": "2026-12-11",
                            "open": 154.0,
                            "high": 156.0,
                            "low": 150.0,
                            "close": 154.41,
                            "volume": 2_000_000,
                        }
                    },
                    "fetched_at_ts": file_mtime - 300.0,
                    "fetched_at_et": "2026-12-11 13:51 ET",
                    "requested_count": 1,
                    "fetched_count": 1,
                    "scope": "all_buckets",
                    "bar_date": "2026-12-11",
                })

                with mock.patch.object(datastore, "bar_path", return_value=bar_file):
                    _, loaded_old, is_live_old, _, _ = serve_luk._load_symbol_bars_with_intraday("TESTSYM", use_intraday=True)
                    self.assertFalse(is_live_old)
                    self.assertAlmostEqual(float(loaded_old["close"].iloc[-1]), 156.95, places=2)

                    serve_luk._INTRADAY_STATE["fetched_at_ts"] = file_mtime + 300.0
                    _, loaded_new, is_live_new, _, _ = serve_luk._load_symbol_bars_with_intraday("TESTSYM", use_intraday=True)
                    self.assertTrue(is_live_new)
                    self.assertAlmostEqual(float(loaded_new["close"].iloc[-1]), 154.41, places=2)
        finally:
            serve_luk.INTRADAY_SNAPSHOT_FILE = saved_snap
            serve_luk._INTRADAY_STATE.update(saved_state)
            serve_luk._ROW_EVAL_CACHE.clear()

    def test_reload_dataset_clears_row_eval_cache(self):
        """POST /api/reload_dataset clears _ROW_EVAL_CACHE."""
        import serve_luk

        saved_state = {
            k: (dict(v) if isinstance(v, dict) else v)
            for k, v in serve_luk._INTRADAY_STATE.items()
        }
        saved_mkt_cache = serve_luk._LATEST_MARKET_DATE_CACHE
        client = serve_luk.app.test_client()

        try:
            serve_luk._ROW_EVAL_CACHE[("DUMMY", -1)] = (12345, {"symbol": "DUMMY"})
            resp = client.post("/api/reload_dataset")
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(len(serve_luk._ROW_EVAL_CACHE), 0)
        finally:
            serve_luk._INTRADAY_STATE.update(saved_state)
            serve_luk._LATEST_MARKET_DATE_CACHE = saved_mkt_cache
            serve_luk._ROW_EVAL_CACHE.clear()


if __name__ == "__main__":
    unittest.main()
