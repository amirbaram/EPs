#!/usr/bin/env python3
"""tests/test_custom_scanner.py — Unit and Regression Tests for Custom Scanner Engine & Server."""
from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import custom_scanner_engine as cse
import serve_custom_scanner


class TestCustomScannerEngine(unittest.TestCase):
    """Test suite verifying mathematical logic, ATH calculations, and EMA alignment filters."""

    def setUp(self):
        # Create a synthetic 250-bar daily dataframe for an ideal uptrending stock near ATH
        dates = pd.date_range("2026-01-01", periods=250, freq="B")
        # Steady uptrend from 100 to 200, current price 198 (1% below ATH of 200)
        prices = np.linspace(100.0, 200.0, 250)
        prices[-1] = 198.0  # ATH is 200.0 (high was at bar 249 or 250)

        highs = prices + 2.0
        lows = prices - 2.0
        opens = prices - 0.5
        closes = prices.copy()
        volumes = np.full(250, 1_000_000.0)

        self.uptrend_df = pd.DataFrame(
            {
                "open": opens,
                "high": highs,
                "low": lows,
                "close": closes,
                "volume": volumes,
            },
            index=dates,
        )

        # Downtrending stock: 200 down to 100, current price 102
        dn_prices = np.linspace(200.0, 100.0, 250)
        dn_prices[-1] = 102.0
        self.downtrend_df = pd.DataFrame(
            {
                "open": dn_prices + 0.5,
                "high": dn_prices + 2.0,
                "low": dn_prices - 2.0,
                "close": dn_prices,
                "volume": np.full(250, 1_000_000.0),
            },
            index=dates,
        )

    def test_compute_symbol_metrics_uptrend(self):
        """Verifies calculation of ATH, distance from ATH, ATR, and bullish stacking."""
        last_dt = str(self.uptrend_df.index[-1])[:10]
        res = cse.compute_symbol_metrics(self.uptrend_df, "TEST_UP", latest_mkt_date=last_dt)
        self.assertIsNotNone(res)
        self.assertEqual(res["symbol"], "TEST_UP")
        self.assertGreater(res["ath"], 198.0)
        # Distance from ATH should be small (<= 2.5%)
        self.assertLessEqual(res["dist_ath_pct"], 2.5)
        # Volume is 1M at ~200 price -> ~$200M turnover
        self.assertGreater(res["dollar_vol_m"], 150.0)
        # Stacking: in a clean linear uptrend, Price > EMA20 > EMA50
        self.assertTrue(res["stack_bull_20_50"])
        self.assertTrue(res["price_above_ema20"])
        self.assertTrue(res["price_above_ema50"])
        self.assertFalse(res["stack_bear_20_50"])

    def test_compute_symbol_metrics_downtrend(self):
        """Verifies calculation of bearish posture and high distance from ATH."""
        last_dt = str(self.downtrend_df.index[-1])[:10]
        res = cse.compute_symbol_metrics(self.downtrend_df, "TEST_DN", latest_mkt_date=last_dt)
        self.assertIsNotNone(res)
        # Distance from ATH: ATH is ~202, price is 102 -> ~49% below ATH
        self.assertGreater(res["dist_ath_pct"], 40.0)
        # Stacking: Price < EMA20 < EMA50
        self.assertTrue(res["stack_bear_20_50"])
        self.assertFalse(res["price_above_ema20"])
        self.assertFalse(res["price_above_ema50"])

    def test_stale_bar_rejection(self):
        """Verifies delisted/stale symbols whose last date < market date are discarded."""
        # Symbol last date is 2026-12-16, benchmark is 2026-12-31
        res = cse.compute_symbol_metrics(self.uptrend_df, "TEST_STALE", latest_mkt_date="2026-12-31")
        self.assertIsNone(res)

    def test_filter_snapshot_logic(self):
        """Verifies in-memory parameterized filtering with combined constraints."""
        df = pd.DataFrame([
            {
                "symbol": "LEADER",
                "full_symbol": "NASDAQ:LEADER",
                "exchange": "NASDAQ",
                "close": 150.0,
                "ath": 155.0,
                "dist_ath_pct": 3.2,
                "atr14": 4.5,
                "atr_pct": 3.0,
                "dollar_vol_m": 250.0,
                "ema9": 148.0,
                "ema20": 145.0,
                "ema50": 140.0,
                "ema200": 120.0,
                "stack_bull_20_50": True,
                "stack_bull_full": True,
                "stack_bear_20_50": False,
                "stack_bear_full": False,
                "sector": "Technology",
                "theme": "AI",
            },
            {
                "symbol": "MID_TIER",
                "full_symbol": "NYSE:MID_TIER",
                "exchange": "NYSE",
                "close": 80.0,
                "ath": 100.0,
                "dist_ath_pct": 20.0,
                "atr14": 2.0,
                "atr_pct": 2.5,
                "dollar_vol_m": 80.0,
                "ema9": 79.0,
                "ema20": 78.0,
                "ema50": 75.0,
                "ema200": 70.0,
                "stack_bull_20_50": True,
                "stack_bull_full": True,
                "stack_bear_20_50": False,
                "stack_bear_full": False,
                "sector": "Healthcare",
                "theme": "Biotech",
            },
            {
                "symbol": "LAGGER",
                "full_symbol": "NASDAQ:LAGGER",
                "exchange": "NASDAQ",
                "close": 40.0,
                "ath": 120.0,
                "dist_ath_pct": 66.7,
                "atr14": 1.2,
                "atr_pct": 3.0,
                "dollar_vol_m": 120.0,
                "ema9": 42.0,
                "ema20": 45.0,
                "ema50": 55.0,
                "ema200": 75.0,
                "stack_bull_20_50": False,
                "stack_bull_full": False,
                "stack_bear_20_50": True,
                "stack_bear_full": True,
                "sector": "Consumer Cyclical",
                "theme": "Retail",
            },
        ])

        # Filter: Max 5% from ATH, min $100M volume, bullish stack
        f1 = cse.filter_snapshot(
            df,
            max_dist_ath_pct=5.0,
            min_dollar_vol_m=100.0,
            ema_stacking="bull_20_50",
        )
        self.assertEqual(len(f1), 1)
        self.assertEqual(f1[0]["symbol"], "LEADER")

        # Filter: Bearish stack
        f2 = cse.filter_snapshot(df, ema_stacking="bear_20_50")
        self.assertEqual(len(f2), 1)
        self.assertEqual(f2[0]["symbol"], "LAGGER")

        # Filter: Min 15% from ATH with min $50M vol
        f3 = cse.filter_snapshot(df, min_dist_ath_pct=15.0, min_dollar_vol_m=50.0)
        self.assertEqual(len(f3), 2)
        syms = [x["symbol"] for x in f3]
        self.assertIn("MID_TIER", syms)
        self.assertIn("LAGGER", syms)

    def test_serve_custom_scanner_endpoints(self):
        """Verifies Flask endpoints /api/scan, /api/chart, and HTML root."""
        client = serve_custom_scanner.app.test_client()

        # 1. Root HTML
        resp = client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Trend & Alignment Screener", resp.data)

        # 2. /api/scan with parameters
        resp_scan = client.get("/api/scan?max_dist_ath_pct=20.0&min_dollar_vol_m=100.0&ema_stacking=bull_20_50")
        self.assertEqual(resp_scan.status_code, 200)
        scan_data = resp_scan.get_json()
        self.assertIn("results", scan_data)
        self.assertIn("count", scan_data)

        # 3. /api/chart for benchmark AAPL
        resp_chart = client.get("/api/chart/AAPL")
        self.assertEqual(resp_chart.status_code, 200)
        chart_data = resp_chart.get_json()
        self.assertEqual(chart_data["symbol"], "AAPL")
        self.assertIn("candles", chart_data)
        self.assertIn("ath", chart_data)
        self.assertGreater(chart_data["ath"], 0.0)
        self.assertIn("ema9", chart_data)
        self.assertIn("ema20", chart_data)
        self.assertIn("ema50", chart_data)
        self.assertIn("ema200", chart_data)

    def test_chart_ux_yaxis_autofit_xaxis_preserve_volume_and_keyboard_nav(self):
        """Regression test: verifies Y-axis autoScale reset on ticker switch, X-axis visible range
        preservation, compact volume priceScale margins, and keyboard navigation."""
        client = serve_custom_scanner.app.test_client()
        html = client.get("/").get_data(as_text=True)

        # 1. Dedicated volume priceScale with compact bottom margins (top: 0.82)
        self.assertIn("volumeSeries.priceScale().applyOptions", html)
        self.assertIn("top: 0.82, bottom: 0", html)

        # 2. Y-axis autoScale re-enabled on ticker switch
        self.assertIn("chart.priceScale('right').applyOptions", html)
        self.assertIn("autoScale: true", html)

        # 3. X-axis logical range preserved across ticker switches with right-side breathing room
        self.assertIn("MIN_RIGHT_OFFSET_BARS", html)
        self.assertIn("getVisibleLogicalRange()", html)
        self.assertIn("setVisibleLogicalRange(", html)

        # 4. Keyboard navigation (ArrowDown, ArrowUp, j/k, Space, Home/End) + scrollIntoView
        self.assertIn("addEventListener('keydown'", html)
        self.assertIn("ArrowDown", html)
        self.assertIn("ArrowUp", html)
        self.assertIn("scrollIntoView", html)


if __name__ == "__main__":
    unittest.main()
