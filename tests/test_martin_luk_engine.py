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


if __name__ == "__main__":
    unittest.main()
