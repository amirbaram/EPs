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

    def test_contraction_filters_and_sorting(self):
        """Verifies min_contraction_score, contraction_tier, in_squeeze_only, and sort_by='contraction_score'."""
        df = pd.DataFrame([
            {
                "symbol": "APLUS", "full_symbol": "NASDAQ:APLUS", "exchange": "NASDAQ",
                "close": 120.0, "ath": 122.0, "dist_ath_pct": 1.6, "atr14": 3.0, "atr_pct": 2.5,
                "dollar_vol_m": 150.0, "ema9": 119.0, "ema20": 117.0, "ema50": 110.0, "ema200": 95.0,
                "sector": "Technology", "theme": "AI",
                "contraction_score": 88.4, "contraction_tier": "Coil A+", "squeeze_bars": 9,
                "accum_score": 74.0, "is_buyout_pin": False,
            },
            {
                "symbol": "COIL", "full_symbol": "NYSE:COIL", "exchange": "NYSE",
                "close": 65.0, "ath": 68.0, "dist_ath_pct": 4.4, "atr14": 1.8, "atr_pct": 2.8,
                "dollar_vol_m": 110.0, "ema9": 64.0, "ema20": 63.0, "ema50": 60.0, "ema200": 52.0,
                "sector": "Industrials", "theme": "Defense",
                "contraction_score": 71.2, "contraction_tier": "Coiling", "squeeze_bars": 0,
                "accum_score": 60.0, "is_buyout_pin": False,
            },
            {
                "symbol": "PINNED", "full_symbol": "NYSE:PINNED", "exchange": "NYSE",
                "close": 50.0, "ath": 51.0, "dist_ath_pct": 1.9, "atr14": 0.2, "atr_pct": 0.4,
                "dollar_vol_m": 120.0, "ema9": 50.0, "ema20": 50.0, "ema50": 49.9, "ema200": 49.0,
                "sector": "Healthcare", "theme": "Biotech",
                "contraction_score": 0.0, "contraction_tier": "Pinned", "squeeze_bars": 20,
                "accum_score": 50.0, "is_buyout_pin": True,
            },
        ])

        res_aplus = cse.filter_snapshot(df, contraction_tier="coil_a_plus")
        self.assertEqual([r["symbol"] for r in res_aplus], ["APLUS"])

        res_coiling = cse.filter_snapshot(df, min_contraction_score=65.0, contraction_tier="exclude_pinned", sort_by="contraction_score", ascending=False)
        self.assertEqual([r["symbol"] for r in res_coiling], ["APLUS", "COIL"])

        res_sqz = cse.filter_snapshot(df, in_squeeze_only=True, contraction_tier="exclude_pinned")
        self.assertEqual([r["symbol"] for r in res_sqz], ["APLUS"])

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
        self.assertIn("contraction", chart_data)
        self.assertIn("contraction_score", chart_data["contraction"])
        self.assertIn("contraction_tier", chart_data["contraction"])
        self.assertIn("overlays", chart_data)
        for k in ("bb_upper", "bb_lower", "kc_upper", "kc_lower", "ols_upper", "ols_lower"):
            self.assertIn(k, chart_data["overlays"])

        # 4. /api/scan with contraction filters & sort
        resp_coil = client.get("/api/scan?min_contraction_score=60&sort_by=contraction_score&ascending=false")
        self.assertEqual(resp_coil.status_code, 200)
        coil_data = resp_coil.get_json()
        self.assertIn("results", coil_data)
        scores = [r["contraction_score"] for r in coil_data["results"] if r.get("contraction_score") is not None]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(sc >= 60.0 for sc in scores))

        # 5. HTML contraction UI elements and off-by-default overlay toggles (NG-3)
        html = resp.data.decode("utf-8")
        for el_id in ("inp-min-coil", "sel-coil-tier", "chk-in-squeeze", "chk-ov-sqz", "chk-ov-ols", "hud-coil-badge"):
            self.assertIn(el_id, html)
        self.assertIn('id="chk-ov-sqz"', html)
        self.assertIn('id="chk-ov-ols"', html)
        self.assertNotIn('id="chk-ov-sqz" onchange="toggleContractionOverlays()" checked', html)
        self.assertNotIn('id="chk-ov-ols" onchange="toggleContractionOverlays()" checked', html)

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

    def test_undercut_low_filter_integration(self):
        """Verifies Pivot Low Undercut metrics, threshold filtering (+/- /0), and 8793 API/UI."""
        # 1. compute_symbol_metrics populates uc_* fields
        last_dt = str(self.uptrend_df.index[-1])[:10]
        metrics = cse.compute_symbol_metrics(self.uptrend_df, "TEST_UC", latest_mkt_date=last_dt)
        self.assertIsNotNone(metrics)
        self.assertIn("uc_has_pivot_low", metrics)
        self.assertIn("uc_cur_depth_atr", metrics)
        self.assertIn("uc_prev_max_depth_atr", metrics)

        # 2. filter_snapshot with undercut_low_only and positive / 0 / negative thresholds
        df = pd.DataFrame([
            {
                "symbol": "UC_DEEP", "full_symbol": "NASDAQ:UC_DEEP", "exchange": "NASDAQ",
                "close": 100.0, "ath": 110.0, "dist_ath_pct": 9.1, "atr14": 2.0, "atr_pct": 2.0,
                "dollar_vol_m": 150.0, "ema9": 101.0, "ema20": 102.0, "ema50": 100.0, "ema200": 95.0,
                "sector": "Technology", "theme": "AI",
                "uc_has_pivot_low": True, "uc_pivot_low_price": 101.0, "uc_pivot_low_date": "2026-10-01",
                "uc_pivot_low_tag": "HL", "uc_cur_depth_atr": 0.35, "uc_prev_max_depth_atr": -0.35,
            },
            {
                "symbol": "UC_TOUCH", "full_symbol": "NYSE:UC_TOUCH", "exchange": "NYSE",
                "close": 50.0, "ath": 55.0, "dist_ath_pct": 9.1, "atr14": 1.0, "atr_pct": 2.0,
                "dollar_vol_m": 120.0, "ema9": 50.5, "ema20": 51.0, "ema50": 50.0, "ema200": 48.0,
                "sector": "Industrials", "theme": "Defense",
                "uc_has_pivot_low": True, "uc_pivot_low_price": 50.0, "uc_pivot_low_date": "2026-10-02",
                "uc_pivot_low_tag": "HL", "uc_cur_depth_atr": 0.0, "uc_prev_max_depth_atr": None,
            },
            {
                "symbol": "UC_NEAR", "full_symbol": "NASDAQ:UC_NEAR", "exchange": "NASDAQ",
                "close": 80.0, "ath": 85.0, "dist_ath_pct": 5.9, "atr14": 2.0, "atr_pct": 2.5,
                "dollar_vol_m": 110.0, "ema9": 80.5, "ema20": 81.0, "ema50": 79.0, "ema200": 75.0,
                "sector": "Technology", "theme": "Cloud",
                "uc_has_pivot_low": True, "uc_pivot_low_price": 79.6, "uc_pivot_low_date": "2026-10-03",
                "uc_pivot_low_tag": "HL", "uc_cur_depth_atr": -0.20, "uc_prev_max_depth_atr": -0.40,
            },
            {
                "symbol": "UC_REPEAT", "full_symbol": "NASDAQ:UC_REPEAT", "exchange": "NASDAQ",
                "close": 70.0, "ath": 80.0, "dist_ath_pct": 12.5, "atr14": 2.0, "atr_pct": 2.8,
                "dollar_vol_m": 130.0, "ema9": 71.0, "ema20": 72.0, "ema50": 73.0, "ema200": 70.0,
                "sector": "Healthcare", "theme": "Biotech",
                "uc_has_pivot_low": True, "uc_pivot_low_price": 71.0, "uc_pivot_low_date": "2026-10-01",
                "uc_pivot_low_tag": "LL", "uc_cur_depth_atr": 0.50, "uc_prev_max_depth_atr": 0.30,
            },
        ])

        # Positive threshold (+0.25): only UC_DEEP (UC_REPEAT already undercut at +0.30)
        res_pos = cse.filter_snapshot(df, undercut_low_only=True, undercut_threshold_atr=0.25)
        self.assertEqual([r["symbol"] for r in res_pos], ["UC_DEEP"])

        # Zero threshold (0.0): UC_DEEP and UC_TOUCH
        res_zero = cse.filter_snapshot(df, undercut_low_only=True, undercut_threshold_atr=0.0)
        self.assertEqual(sorted(r["symbol"] for r in res_zero), ["UC_DEEP", "UC_TOUCH"])

        # Negative threshold (-0.25): UC_DEEP, UC_TOUCH, and UC_NEAR
        res_neg = cse.filter_snapshot(df, undercut_low_only=True, undercut_threshold_atr=-0.25)
        self.assertEqual(sorted(r["symbol"] for r in res_neg), ["UC_DEEP", "UC_NEAR", "UC_TOUCH"])

        # 3. Flask /api/scan, /api/chart, and HTML controls (unchecked by default)
        client = serve_custom_scanner.app.test_client()
        html = client.get("/").get_data(as_text=True)
        self.assertIn('id="chk-undercut-low"', html)
        self.assertIn('id="inp-undercut-thr"', html)
        self.assertNotIn('id="chk-undercut-low" onchange="runScan()" checked', html)

        resp_scan = client.get("/api/scan?undercut_low_only=true&undercut_threshold_atr=-0.5")
        self.assertEqual(resp_scan.status_code, 200)
        scan_json = resp_scan.get_json()
        self.assertIn("results", scan_json)
        for r in scan_json["results"]:
            self.assertTrue(r.get("uc_is_undercut"))

        resp_chart = client.get("/api/chart/AAPL")
        self.assertEqual(resp_chart.status_code, 200)
        chart_json = resp_chart.get_json()
        self.assertIn("undercut", chart_json)
        self.assertIn("uc_has_pivot_low", chart_json["undercut"])
        self.assertIn("uc_cur_depth_atr", chart_json["undercut"])


if __name__ == "__main__":
    unittest.main()
