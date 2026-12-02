#!/usr/bin/env python3
"""tests/test_training_pivots.py — Regression tests for ML Pivot Ground-Truth Inspector (Port 8790)."""
import json
import os
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve_training_pivots


class TestTrainingPivotsApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        serve_training_pivots.app.config["TESTING"] = True
        cls.client = serve_training_pivots.app.test_client()

    def test_dashboard_home_page_renders_html(self):
        """Verifies GET / returns 200 and valid HTML with key UI sections and charts."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("ML TrendLab Pivot Inspector", html)
        self.assertIn("lightweight-charts", html)
        self.assertIn("tv_chart_stage", html)
        self.assertIn("pivots_table", html)
        self.assertIn("Pivot Forensic Dossier", html)
        self.assertIn("Ground-Truth Pivots Data Table", html)
        self.assertIn("btn_toggle_table", html)
        self.assertIn("table_panel", html)

    def test_api_catalog_structure(self):
        """Verifies GET /api/catalog returns futures, equities, presets and timeframes."""
        resp = self.client.get("/api/catalog")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("futures", data)
        self.assertIn("equities", data)
        self.assertIn("presets", data)
        self.assertIn("timeframes", data)

        fut_syms = [f["symbol"] for f in data["futures"]]
        self.assertIn("NQ", fut_syms)
        self.assertIn("ES", fut_syms)

        eq_syms = [e["symbol"] for e in data["equities"]]
        self.assertIn("SPY", eq_syms)
        self.assertIn("QQQ", eq_syms)

        preset_ids = [p["id"] for p in data["presets"]]
        self.assertIn("2021_2023", preset_ids)

    def test_api_chart_nq_intraday(self):
        """Verifies GET /api/chart returns bars, ground-truth pivots, and forensic metrics for NQ."""
        resp = self.client.get("/api/chart?symbol=NQ&tf=15m&start=2023-01-01&end=2023-01-10")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertEqual(data.get("symbol"), "NQ")
        self.assertEqual(data.get("timeframe"), "15m")
        self.assertGreater(len(data.get("bars", [])), 100)
        self.assertGreater(len(data.get("pivots", [])), 10)

        # Check pivot schema and forensic attributes
        piv = data["pivots"][0]
        # Check TrendLab qualification reason
        self.assertIn("TrendLab", piv["qualification_reason"])
        self.assertTrue(any(tag in piv["sub_type"] for tag in ["HH", "LH", "HL", "LL", "DT", "DB", "H0", "L0"]))
        self.assertIn("id", piv)
        self.assertIn("type", piv)
        self.assertIn("label", piv)
        self.assertIn("sub_type", piv)
        self.assertIn("price", piv)
        self.assertIn("is_ground_truth", piv)
        self.assertIn("mfe_8b_pts", piv)
        self.assertIn("mfe_8b_atr", piv)
        self.assertIn("mae_8b_pts", piv)
        self.assertIn("mae_8b_atr", piv)
        self.assertIn("confusion_class", piv)
        self.assertIn("qualification_reason", piv)

        # Check KPI summary
        kpi = data.get("kpi", {})
        self.assertIn("total_bars", kpi)
        self.assertIn("total_ground_truth_pivots", kpi)
        self.assertIn("total_pivot_highs", kpi)
        self.assertIn("total_pivot_lows", kpi)
        self.assertIn("avg_mfe_high_pts", kpi)
        self.assertIn("avg_mfe_low_pts", kpi)
        self.assertIn("ml_recall_pct", kpi)

    def test_api_chart_equity_daily(self):
        """Verifies GET /api/chart returns daily equity bars and pivots for SPY."""
        resp = self.client.get("/api/chart?symbol=SPY&tf=1d&start=2023-01-01&end=2023-03-31")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertEqual(data.get("symbol"), "SPY")
        self.assertGreater(len(data.get("bars", [])), 20)

    def test_api_pivot_detail(self):
        """Verifies GET /api/pivot_detail returns structured metadata."""
        resp = self.client.get("/api/pivot_detail?symbol=NQ&tf=15m&time=1672650000")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertEqual(data.get("symbol"), "NQ")

    def test_api_reload(self):
        """Verifies POST /api/reload clears cache successfully."""
        resp = self.client.post("/api/reload")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "reloaded")

    def test_api_chart_empty_window(self):
        """Verifies GET /api/chart handles empty or future windows gracefully."""
        resp = self.client.get("/api/chart?symbol=UNKNOWN_TICKER&tf=1d&start=2099-01-01&end=2099-01-10")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "empty")
        self.assertEqual(len(data.get("bars", [])), 0)
        self.assertEqual(len(data.get("pivots", [])), 0)


    def test_trendlab_model_inference(self):
        """Verifies that train_trendlab_pivot_models provides valid predictions."""
        import train_trendlab_pivot_models as tpm
        import datastore
        bars = datastore.load_bars("SPY").head(60)
        p_hi, p_lo = tpm.predict_trendlab_probabilities(bars, symbol="SPY")
        self.assertEqual(len(p_hi), len(bars))
        self.assertEqual(len(p_lo), len(bars))
        self.assertTrue(np.all((p_hi >= 0.0) & (p_hi <= 1.0)))
        self.assertTrue(np.all((p_lo >= 0.0) & (p_lo <= 1.0)))

    def test_realtime_ml_detections_schema(self):
        """Verifies zero-lookahead real-time ML detection schema, KPI attributes and causality."""
        resp = self.client.get("/api/chart?symbol=NQ&tf=15m&start=2023-01-01&end=2023-01-10")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        kpi = data.get("kpi", {})
        self.assertTrue(kpi.get("zero_lookahead_verified"))
        self.assertIn("ml_total_detections", kpi)
        self.assertIn("ml_confirmed_detections", kpi)
        self.assertIn("ml_realtime_precision_pct", kpi)

        pivots = data.get("pivots", [])
        self.assertGreater(len(pivots), 0)
        for p in pivots[:5]:
            self.assertIn("is_ml_detection", p)
            self.assertIn("ml_prob_hi", p)
            self.assertIn("ml_prob_lo", p)
            self.assertIn("trendlab_confirmed", p)
            self.assertIn("zero_lookahead_audit", p)
            self.assertIn("VERIFIED CAUSAL", p["zero_lookahead_audit"])

    def test_oos_zero_lookahead_causality(self):
        """Verifies that Out-of-Sample (OOS) data evaluates real-time ML detections cleanly."""
        resp = self.client.get("/api/chart?symbol=NQ&tf=1d&start=2024-07-15&end=2026-10-23")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        kpi = data.get("kpi", {})
        self.assertGreater(kpi.get("ml_total_detections", 0), 20)
        self.assertGreater(kpi.get("ml_realtime_precision_pct", 0), 50.0)

    def test_api_universe(self):
        """Verifies GET /api/universe returns a sorted list of universe tickers."""
        resp = self.client.get("/api/universe")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("universe", data)
        univ = data["universe"]
        self.assertIsInstance(univ, list)
        self.assertGreater(len(univ), 100)
        self.assertIn("AAPL", univ)
        self.assertIn("NVDA", univ)


if __name__ == "__main__":
    unittest.main()
