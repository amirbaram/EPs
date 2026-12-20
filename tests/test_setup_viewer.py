#!/usr/bin/env python3
"""tests/test_setup_viewer.py — Regression tests for serve_setups.py (Port 8796)."""

import unittest
import datastore
import serve_setups as ss
import serve_optimized_ep as ep8787
import trendlab


class TestSetupViewer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = ss.app.test_client()

    def test_index_ui_elements(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")
        for tok in (
            "tab_ep",
            "tab_qm_breakout",
            "tab_high_tight_flag",
            "tab_flat_base",
            "tab_uptrend",
            "tab_undercut_uptrend",
            "tab_ma_undercut",
            "tab_gap_undercut",
            "chk_ep_uc_low",
            "inp_ep_uc_thr",
            "chk_st_uc_low",
            "inp_st_uc_thr",
            "sel_ep_quality",
            "sel_ep_liq",
            "sel_ep_adr",
            "sel_st_liq",
            "sel_st_adr",
            "btn_sort_ev",
            "btn_sort_hold",
            "btn_sort_coil",
            "btn_sort_accum",
            "btn_st_sort_coil",
            "btn_st_sort_accum",
            "ArrowDown",
            "ArrowUp",
            "rightOffset",
            "getVisibleLogicalRange",
            "setVisibleLogicalRange",
        ):
            self.assertIn(tok, html, f"Missing UI element: {tok}")

    def test_api_summary_and_disk_cache(self):
        resp = self.client.get("/api/summary")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("counts", data)
        for key in ("ep", "qm_breakout", "high_tight_flag", "flat_base", "uptrend", "undercut_uptrend", "ma_undercut", "gap_undercut"):
            self.assertIn(key, data["counts"])
            self.assertGreaterEqual(data["counts"][key], 0)
        self.assertTrue(ss.DISK_CACHE_PATH.exists(), "Disk cache should be persisted for fast restarts")

    def test_ep_exact_parity_with_8787(self):
        resp = self.client.get("/api/setups?setup=ep")
        self.assertEqual(resp.status_code, 200)
        items_8796 = resp.get_json()["items"]
        items_8787 = ep8787.get_active_watchlist()
        self.assertEqual(len(items_8796), len(items_8787))
        self.assertEqual(
            {x["symbol"] for x in items_8796},
            {x["symbol"] for x in items_8787},
        )

    def test_structural_setups_and_filters(self):
        for key in ("qm_breakout", "high_tight_flag", "flat_base"):
            resp = self.client.get(f"/api/setups?setup={key}")
            self.assertEqual(resp.status_code, 200)
            data = resp.get_json()
            self.assertEqual(data["setup"], key)
            for it in data["items"]:
                self.assertIn("symbol", it)
                self.assertIn("sector", it)
                self.assertIn("theme", it)
                self.assertIn("trigger_price", it)
                self.assertIn("stop_price", it)
                self.assertIn("rs_score", it)

            resp_rs = self.client.get(f"/api/setups?setup={key}&min_rs=80")
            self.assertEqual(resp_rs.status_code, 200)
            for it in resp_rs.get_json()["items"]:
                self.assertGreaterEqual(float(it["rs_score"]), 80.0)

            resp_liq = self.client.get(f"/api/setups?setup={key}&min_dvol_m=100&min_adr=3")
            self.assertEqual(resp_liq.status_code, 200)
            for it in resp_liq.get_json()["items"]:
                self.assertGreaterEqual(float(it["dvol_m"]), 100.0)
                self.assertGreaterEqual(float(it["adr_pct"]), 3.0)

        # Verify EP liquidity + ADR filtering too
        resp_ep_liq = self.client.get("/api/setups?setup=ep&min_dvol_m=100&min_adr=3")
        self.assertEqual(resp_ep_liq.status_code, 200)
        for it in resp_ep_liq.get_json()["items"]:
            self.assertGreaterEqual(float(it["dvol_m"]), 100.0)
            self.assertGreaterEqual(float(it["adr_pct"]), 3.0)

        # Verify coiling (contraction_score) and accum_score presence & descending sort
        for setup_key in ("ep", "qm_breakout"):
            for sort_col in ("contraction_score", "accum_score"):
                r = self.client.get(f"/api/setups?setup={setup_key}&sort_by={sort_col}&sort_dir=desc")
                self.assertEqual(r.status_code, 200)
                items = r.get_json()["items"]
                self.assertGreater(len(items), 0)
                for it in items:
                    self.assertIn("contraction_score", it)
                    self.assertIn("accum_score", it)
                vals = [float(it[sort_col]) if it[sort_col] is not None else -1.0 for it in items]
                self.assertEqual(vals, sorted(vals, reverse=True))

    def test_api_chart_on_demand(self):
        resp = self.client.get("/api/chart?symbol=SPY&setup=qm_breakout&history=6m")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data["symbol"], "SPY")
        self.assertGreater(len(data["candles"]), 50)
        self.assertGreater(len(data["ema10"]), 20)
        self.assertGreater(len(data["sma50"]), 20)

    def test_chart_resets_yaxis_autoscale_on_ticker_switch(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")

        fn_start = html.find("async function reloadCurrentChart()")
        self.assertNotEqual(fn_start, -1, "reloadCurrentChart() missing")
        fn_end = html.find("function rowHtml(", fn_start)
        self.assertNotEqual(fn_end, -1)
        fn_body = html[fn_start:fn_end]

        self.assertIn("chartReqSeq", fn_body)
        self.assertIn("chart.priceScale('right').applyOptions({ autoScale: false })", fn_body)
        self.assertIn("autoScale: true", fn_body)
        self.assertIn("requestAnimationFrame(resetYAxis)", fn_body)

        idx_remove = fn_body.find("removePriceLine")
        idx_set_data = fn_body.find("candleSeries.setData")
        self.assertNotEqual(idx_remove, -1)
        self.assertNotEqual(idx_set_data, -1)
        self.assertLess(idx_remove, idx_set_data, "Previous ticker price lines must be cleared before setting new candle data")

    def test_uptrend_setup_and_undercut_low_filter_on_port_8796(self):
        """Verifies Uptrend setup (DCLadderStructV6) and optional Undercut Low filter on Port 8796."""
        html = self.client.get("/").data.decode("utf-8")
        self.assertNotIn('id="chk_ep_uc_low" onchange="loadSetups()" checked', html)
        self.assertNotIn('id="chk_st_uc_low" onchange="loadSetups()" checked', html)

        # 1. /api/setups?setup=uptrend with standard 8796 filters
        r_up = self.client.get("/api/setups?setup=uptrend&min_rs=70&min_dvol_m=100&min_adr=2")
        self.assertEqual(r_up.status_code, 200)
        up_data = r_up.get_json()
        self.assertEqual(up_data["setup"], "uptrend")
        self.assertGreater(len(up_data["items"]), 0)
        for it in up_data["items"][:25]:
            self.assertEqual(it["setup"], "uptrend")
            self.assertEqual(it["regime"], "UPTREND")
            self.assertIn(it["state"], ("impulse", "pullback"))
            self.assertGreaterEqual(float(it["rs_score"]), 70.0)
            self.assertGreaterEqual(float(it["dvol_m"]), 100.0)
            self.assertGreaterEqual(float(it["adr_pct"]), 2.0)
            self.assertIn("legs", it)
            self.assertIn("phase_name", it)
            self.assertIn("early_lock", it)
            self.assertIn("trigger_price", it)
            self.assertIn("stop_price", it)

        # State filter: impulse / pullback / early
        r_imp = self.client.get("/api/setups?setup=uptrend&state=impulse")
        self.assertEqual(r_imp.status_code, 200)
        for it in r_imp.get_json()["items"][:20]:
            self.assertEqual(it["state"], "impulse")

        r_pb = self.client.get("/api/setups?setup=uptrend&state=pullback")
        self.assertEqual(r_pb.status_code, 200)
        for it in r_pb.get_json()["items"][:20]:
            self.assertEqual(it["state"], "pullback")

        # 2. Optional Undercut Low filter across Uptrend and EP setups
        for setup_k in ("uptrend", "ep"):
            r_uc = self.client.get(
                f"/api/setups?setup={setup_k}&undercut_low_only=true&undercut_threshold_atr=-0.5"
            )
            self.assertEqual(r_uc.status_code, 200)
            for it in r_uc.get_json()["items"]:
                self.assertTrue(it["uc_is_undercut"])
                self.assertTrue(it["uc_has_pivot_low"])
                self.assertGreaterEqual(float(it["uc_cur_depth_atr"]), -0.5)
                prev_d = it.get("uc_prev_max_depth_atr")
                self.assertTrue(prev_d is None or float(prev_d) < -0.5)

        # 3. /api/chart includes undercut payload for Uptrend
        r_ch = self.client.get("/api/chart?symbol=SPY&setup=uptrend&history=6m")
        self.assertEqual(r_ch.status_code, 200)
        ch_d = r_ch.get_json()
        self.assertIn("undercut", ch_d)
        self.assertIn("uc_has_pivot_low", ch_d["undercut"])

        # 4. TrendLab parity check on sample Uptrend items
        for it in up_data["items"][:10]:
            b = datastore.load_bars(it["symbol"])
            tail = b.iloc[-360:].copy() if len(b) > 360 else b.copy()
            tl_st = trendlab._compute(tail)["structure"]
            self.assertEqual(int(tl_st[-1]), trendlab.S_UP)

    def test_undercut_uptrend_setup_on_port_8796(self):
        """Verifies Undercut Uptrend setup (prev-day uptrend + today pivot-low first undercut) on Port 8796."""
        for thr in (0.0, 0.2, -0.3):
            r = self.client.get(f"/api/setups?setup=undercut_uptrend&undercut_threshold_atr={thr}")
            self.assertEqual(r.status_code, 200)
            data = r.get_json()
            self.assertEqual(data["setup"], "undercut_uptrend")
            self.assertIn("total_reclaim", data)
            self.assertIn("total_below", data)
            self.assertIn("total_broken", data)
            for it in data["items"][:25]:
                self.assertEqual(it["setup"], "undercut_uptrend")
                self.assertIn(it["state"], ("reclaim", "below"))
                self.assertTrue(it["uc_is_undercut"])
                self.assertTrue(it["uc_has_pivot_low"])
                self.assertGreaterEqual(float(it["uc_cur_depth_atr"]), thr)
                prev_d = it.get("uc_prev_max_depth_atr")
                self.assertTrue(prev_d is None or float(prev_d) < thr)
                self.assertIn("uptrend_broken_today", it)
                self.assertIn("today_low", it)

        # Positive threshold should include or specifically allow broken uptrend days (close >= or < pivot low)
        for st_f in ("reclaim", "below", "broken"):
            r_st = self.client.get(
                f"/api/setups?setup=undercut_uptrend&undercut_threshold_atr=-0.3&state={st_f}&min_rs=70&min_dvol_m=50&min_adr=2&stage2=stage2"
            )
            self.assertEqual(r_st.status_code, 200)
            for it in r_st.get_json()["items"][:20]:
                self.assertGreaterEqual(float(it["rs_score"]), 70.0)
                self.assertGreaterEqual(float(it["dvol_m"]), 50.0)
                self.assertGreaterEqual(float(it["adr_pct"]), 2.0)
                self.assertTrue(it["stage2"])
                if st_f == "broken":
                    self.assertTrue(it["uptrend_broken_today"])
                else:
                    self.assertEqual(it["state"], st_f)

        # /api/chart works for undercut_uptrend
        r_ch = self.client.get("/api/chart?symbol=SPY&setup=undercut_uptrend&history=6m")
        self.assertEqual(r_ch.status_code, 200)
        ch_d = r_ch.get_json()
        self.assertIn("undercut", ch_d)
        self.assertIn("uc_has_pivot_low", ch_d["undercut"])

        # GMAB parity check when latest bar in datastore is 2026-12-04
        gmab_df = datastore.load_bars("GMAB")
        if gmab_df is not None and not gmab_df.empty and str(gmab_df.index[-1].date()) == "2026-12-04":
            for thr in (0.0, 0.25):
                r_gmab = self.client.get(f"/api/setups?setup=undercut_uptrend&undercut_threshold_atr={thr}")
                self.assertEqual(r_gmab.status_code, 200)
                gmab_hits = [x for x in r_gmab.get_json()["items"] if x["symbol"] == "GMAB"]
                self.assertEqual(len(gmab_hits), 1, f"GMAB should appear in undercut_uptrend at thr={thr}")
                g = gmab_hits[0]
                self.assertEqual(g["uc_pivot_low_date"], "2026-11-30")
                self.assertEqual(g["state"], "reclaim")
                self.assertTrue(g["uptrend_broken_today"])
            r_gch = self.client.get("/api/chart?symbol=GMAB&setup=undercut_uptrend&history=6m")
            self.assertEqual(r_gch.status_code, 200)
            self.assertEqual(r_gch.get_json()["undercut"]["uc_pivot_low_date"], "2026-11-30")

    def test_ma_undercut_setup_on_port_8796(self):
        """Verifies MA Undercut setup (10E / 20E / 50S over Uptrend + Luk Leading + 8793 Bullish) on Port 8796."""
        valid_sources = {"Uptrend", "Luk Leading", "8793 Bullish", "8793 Super Ribbon"}
        valid_mas = {"ema10", "ema20", "sma50"}

        for thr in (0.0, 0.2, -0.2):
            r = self.client.get(f"/api/setups?setup=ma_undercut&undercut_threshold_atr={thr}")
            self.assertEqual(r.status_code, 200)
            data = r.get_json()
            self.assertEqual(data["setup"], "ma_undercut")
            self.assertIn("total_ema10", data)
            self.assertIn("total_ema20", data)
            self.assertIn("total_sma50", data)
            for it in data["items"][:25]:
                self.assertEqual(it["setup"], "ma_undercut")
                self.assertIn(it["state"], ("reclaim", "below"))
                self.assertTrue(len(it.get("ma_sources") or []) >= 1)
                self.assertTrue(set(it["ma_sources"]).issubset(valid_sources))
                self.assertTrue(len(it.get("uc_ma_list") or []) >= 1)
                self.assertTrue(set(it["uc_ma_list"]).issubset(valid_mas))
                self.assertGreaterEqual(int(it["uc_ma_consec_above"]), 5)
                self.assertGreaterEqual(float(it["uc_cur_depth_atr"]), thr)

        for st_f in ("ema10", "ema20", "sma50", "reclaim", "below"):
            r_st = self.client.get(
                f"/api/setups?setup=ma_undercut&undercut_threshold_atr=-0.2&state={st_f}&min_rs=70&min_dvol_m=50&min_adr=2&stage2=stage2"
            )
            self.assertEqual(r_st.status_code, 200)
            for it in r_st.get_json()["items"][:20]:
                self.assertGreaterEqual(float(it["rs_score"]), 70.0)
                self.assertGreaterEqual(float(it["dvol_m"]), 50.0)
                self.assertGreaterEqual(float(it["adr_pct"]), 2.0)
                self.assertTrue(it["stage2"])
                if st_f in valid_mas:
                    self.assertIn(st_f, it["uc_ma_list"])
                else:
                    self.assertEqual(it["state"], st_f)

        r_ch = self.client.get("/api/chart?symbol=SPY&setup=ma_undercut&history=6m")
        self.assertEqual(r_ch.status_code, 200)
        ch_d = r_ch.get_json()
        self.assertIn("ma_undercut", ch_d)
        self.assertIsNotNone(ch_d["ma_undercut"])
        self.assertIn("uc_ma_details", ch_d["ma_undercut"])

    def test_gap_undercut_setup_on_port_8796(self):
        """Verifies Gap Undercut (Drendel Support Gaps over Uptrend + Luk Leading + 8793 Bullish) on Port 8796."""
        valid_sources = {"Uptrend", "Luk Leading", "8793 Bullish", "8793 Super Ribbon"}
        for thr in (0.0, 0.2, -0.2):
            r = self.client.get(f"/api/setups?setup=gap_undercut&undercut_threshold_atr={thr}")
            self.assertEqual(r.status_code, 200)
            data = r.get_json()
            self.assertEqual(data["setup"], "gap_undercut")
            self.assertIn("total_inside", data)
            self.assertIn("total_reclaim", data)
            self.assertIn("total_broken", data)
            for it in data["items"][:25]:
                self.assertEqual(it["setup"], "gap_undercut")
                self.assertIn(it["state"], ("reclaim", "inside", "broken"))
                self.assertEqual(it["uc_gap_prev_state"], "support")
                self.assertTrue(len(it.get("ma_sources") or []) >= 1)
                self.assertTrue(set(it["ma_sources"]).issubset(valid_sources))
                self.assertGreaterEqual(float(it["uc_cur_depth_atr"]), thr)
                gp = it["uc_gap_primary"]
                self.assertGreater(float(gp["gap_top"]), float(gp["gap_bottom"]))

        for st_f in ("reclaim", "inside", "broken", "with_untested", "untested"):
            r_st = self.client.get(
                f"/api/setups?setup=gap_undercut&undercut_threshold_atr=-0.2&state={st_f}&min_rs=70&min_dvol_m=50&min_adr=2&stage2=stage2"
            )
            self.assertEqual(r_st.status_code, 200)
            for it in r_st.get_json()["items"][:20]:
                self.assertGreaterEqual(float(it["rs_score"]), 70.0)
                self.assertGreaterEqual(float(it["dvol_m"]), 50.0)
                self.assertGreaterEqual(float(it["adr_pct"]), 2.0)
                self.assertTrue(it["stage2"])
                if st_f in ("reclaim", "inside", "broken"):
                    self.assertEqual(it["state"], st_f)
                elif st_f == "untested":
                    self.assertEqual(it["uc_gap_prev_state"], "untested")
                elif st_f == "with_untested":
                    self.assertIn(it["uc_gap_prev_state"], ("support", "untested"))

        r_ch = self.client.get("/api/chart?symbol=SPY&setup=gap_undercut&history=6m")
        self.assertEqual(r_ch.status_code, 200)
        ch_d = r_ch.get_json()
        self.assertIn("drendel_gaps", ch_d)
        self.assertIsNotNone(ch_d["drendel_gaps"])
        self.assertIn("active_gaps", ch_d["drendel_gaps"])

    def test_uc_cache_bounded_and_release_memory(self):
        """Regression test: _UC_CACHE stays bounded to <= _UC_CACHE_MAX and _release_memory runs cleanly."""
        import serve_setups as ss
        from unittest.mock import patch

        orig = dict(ss._UC_CACHE)
        try:
            ss._UC_CACHE.clear()
            with patch.object(ss.datastore, "bar_path") as m_path, \
                 patch.object(ss.datastore, "load_bars", return_value=None), \
                 patch.object(ss.undercut_detectors, "compute_latest_pivot_low_undercut_state", return_value={"ok": True}):
                m_path.return_value.exists.return_value = True
                m_path.return_value.stat.return_value.st_mtime = 123.0
                for i in range(ss._UC_CACHE_MAX + 25):
                    ss._get_undercut_state(f"SYM{i}")
            self.assertLessEqual(len(ss._UC_CACHE), ss._UC_CACHE_MAX)
        finally:
            ss._UC_CACHE.clear()
            ss._UC_CACHE.update(orig)
        ss._release_memory()


if __name__ == "__main__":
    unittest.main()
