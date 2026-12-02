import datetime as dt
import json
import tempfile
import unittest
import time
from pathlib import Path
from zoneinfo import ZoneInfo
import nq_auto_trader
import nq_ml_engine
import serve_watchlist


class TestWatchlistViewer(unittest.TestCase):
    def setUp(self):
        serve_watchlist.app.config["TESTING"] = True
        self.client = serve_watchlist.app.test_client()
        self._orig_wl_file = serve_watchlist.WATCHLISTS_FILE
        self._tmp_dir = tempfile.TemporaryDirectory()
        serve_watchlist.WATCHLISTS_FILE = Path(self._tmp_dir.name) / "test_watchlists.json"

    def tearDown(self):
        serve_watchlist.WATCHLISTS_FILE = self._orig_wl_file
        self._tmp_dir.cleanup()

    def test_index_html_renders_all_core_controls(self):
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("EP Chart & Watchlist Studio", html)
        self.assertIn("toggleRatioMode()", html)
        self.assertIn("toggleInfoPanel()", html)
        self.assertIn("cfg_larsson", html)
        self.assertIn("cfg_ep_markers", html)
        self.assertIn("cfg_climax_markers", html)
        self.assertIn("cfg_pivot_low_markers", html)
        self.assertIn("cfg_climax_thresh", html)
        self.assertIn("cfg_pivot_intrabar_price", html)
        self.assertIn("fmtPivotIntrabarSuffix", html)
        self.assertIn("exh_intrabar_trig_row", html)
        self.assertIn("cfg_ema_span_0", html)
        self.assertIn("crosshairMarkerVisible: false", html)
        self.assertIn("ml_exhaustion_card", html)
        self.assertIn("piv_ut_low_val", html)
        self.assertIn("piv_dt_high_val", html)
        self.assertIn("piv_dt_low_val", html)
        self.assertIn("setDrawTool", html)

    def test_catalog_endpoint_includes_stocks_spdr_sectors_themes(self):
        resp = self.client.get("/api/catalog?limit=50")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("etfs", data)
        self.assertIn("sectors", data)
        self.assertIn("themes", data)
        self.assertIn("stocks", data)
        self.assertGreater(len(data["etfs"]), 20)
        self.assertGreater(len(data["sectors"]), 100)
        self.assertGreater(len(data["themes"]), 50)
        self.assertGreater(len(data["stocks"]), 10)

        etf_syms = {x["symbol"] for x in data["etfs"]}
        self.assertIn("XBI", etf_syms)
        self.assertIn("XLK", etf_syms)
        self.assertIn("SPY", etf_syms)

    def test_watchlists_crud_operations(self):
        # 1. Initial GET creates default watchlists
        r1 = self.client.get("/api/watchlists")
        self.assertEqual(r1.status_code, 200)
        d1 = r1.get_json()
        self.assertGreaterEqual(len(d1["groups"]), 4)

        # 2. Create a new watchlist group
        r2 = self.client.post(
            "/api/watchlists",
            data=json.dumps({"action": "create_group", "name": "Biotech & Ratios"}),
            content_type="application/json",
        )
        self.assertEqual(r2.status_code, 200)
        d2 = r2.get_json()
        new_gid = d2["active_group_id"]
        self.assertTrue(any(g["name"] == "Biotech & Ratios" for g in d2["groups"]))

        # 3. Add a SPDR ETF, a Sector, and a Ratio chart to the new group
        for item_id in ["XBI", "SECTOR:Biotechnology", "RATIO:XBI|SPY"]:
            r_add = self.client.post(
                "/api/watchlists",
                data=json.dumps({"action": "add_item", "group_id": new_gid, "id": item_id}),
                content_type="application/json",
            )
            self.assertEqual(r_add.status_code, 200)

        # 4. Update item flag and notes
        r_upd = self.client.post(
            "/api/watchlists",
            data=json.dumps({
                "action": "update_item",
                "group_id": new_gid,
                "id": "XBI",
                "flag": "green",
                "notes": "Key Biotech Breakout Level",
            }),
            content_type="application/json",
        )
        d_upd = r_upd.get_json()
        grp = next(g for g in d_upd["groups"] if g["id"] == new_gid)
        xbi_item = next(it for it in grp["items"] if it["id"] == "XBI")
        self.assertEqual(xbi_item["flag"], "green")
        self.assertEqual(xbi_item["notes"], "Key Biotech Breakout Level")

        # 5. Remove item
        r_rem = self.client.post(
            "/api/watchlists",
            data=json.dumps({"action": "remove_item", "group_id": new_gid, "id": "XBI"}),
            content_type="application/json",
        )
        d_rem = r_rem.get_json()
        grp_after = next(g for g in d_rem["groups"] if g["id"] == new_gid)
        self.assertFalse(any(it["id"] == "XBI" for it in grp_after["items"]))

    def test_chart_stock_spdr_sector_theme_and_ratio(self):
        # 1. Single Stock (NVDA) with custom EMA spans (e.g. 12 EMA instead of 8 EMA)
        r_stk = self.client.get("/api/chart?symbol=NVDA&history=1y&larsson_fastest=32&ema_spans=12,10,20,21&sma_spans=50,150")
        self.assertEqual(r_stk.status_code, 200)
        d_stk = r_stk.get_json()
        self.assertFalse(d_stk["is_ratio"])
        self.assertGreater(len(d_stk["bars"]), 100)
        self.assertEqual(d_stk["larsson_spans"], [32, 35, 50, 58])
        self.assertEqual(d_stk["ema_spans"], [12, 10, 20, 21])
        self.assertEqual(d_stk["sma_spans"], [50, 150])
        self.assertEqual(len(d_stk["emas"]), 4)
        self.assertIn("ret_1m", d_stk["performance"])
        self.assertIsInstance(d_stk["ep_events"], list)
        self.assertIn("exhaustion", d_stk)
        self.assertIn("current_prob_pct", d_stk["exhaustion"])
        self.assertGreaterEqual(d_stk["exhaustion"]["current_prob_pct"], 0.0)
        self.assertLessEqual(d_stk["exhaustion"]["current_prob_pct"], 100.0)

        # 2. SPDR Sector ETF (XBI) — verifies universal ML exhaustion works without an EP event
        r_etf = self.client.get("/api/chart?symbol=XBI&history=1y")
        self.assertEqual(r_etf.status_code, 200)
        d_etf = r_etf.get_json()
        self.assertEqual(d_etf["part_a"]["type"], "etf")
        self.assertGreater(len(d_etf["bars"]), 100)
        self.assertIn("current_prob_pct", d_etf["exhaustion"])

        # 3. Sector Composite Index (SECTOR:Semiconductors)
        r_sec = self.client.get("/api/chart?symbol=SECTOR:Semiconductors&history=1y")
        self.assertEqual(r_sec.status_code, 200)
        d_sec = r_sec.get_json()
        self.assertEqual(d_sec["part_a"]["type"], "sector")
        self.assertGreater(len(d_sec["bars"]), 50)
        self.assertIn("current_prob_pct", d_sec["exhaustion"])

        # 4. Theme Composite Index (THEME:Artificial Intelligence)
        r_thm = self.client.get("/api/chart?symbol=THEME:Artificial%20Intelligence&history=1y")
        self.assertEqual(r_thm.status_code, 200)
        d_thm = r_thm.get_json()
        self.assertEqual(d_thm["part_a"]["type"], "theme")
        self.assertGreater(len(d_thm["bars"]), 50)

        # 5. Ratio Chart: Sector vs SPDR ETF (SECTOR:Biotechnology ÷ XBI)
        r_rat = self.client.get("/api/chart?symbol=SECTOR:Biotechnology&compare=XBI&history=1y")
        self.assertEqual(r_rat.status_code, 200)
        d_rat = r_rat.get_json()
        self.assertTrue(d_rat["is_ratio"])
        self.assertIsNotNone(d_rat["performance_a"])
        self.assertIsNotNone(d_rat["performance_b"])
        self.assertGreater(len(d_rat["bars"]), 50)
        self.assertIn("current_prob_pct", d_rat["exhaustion"])

        # 6. 4-Model Structural Pivot Suite Detection + Intrabar Trigger Prices on TWLO & MRNA
        r_twlo = self.client.get("/api/chart?symbol=TWLO&history=1y")
        self.assertEqual(r_twlo.status_code, 200)
        ex_twlo = r_twlo.get_json()["exhaustion"]
        self.assertIn("pivots_current", ex_twlo)
        self.assertIn("pivots_5d_peak", ex_twlo)
        self.assertIn("ut_high_events", ex_twlo)
        self.assertIn("ut_low_events", ex_twlo)
        self.assertIn("dt_high_events", ex_twlo)
        self.assertIn("dt_low_events", ex_twlo)
        ut_hi_50 = [e for e in ex_twlo["ut_high_events"] if e["prob_pct"] >= 50.0]
        ut_lo_50 = [e for e in ex_twlo["ut_low_events"] if e["prob_pct"] >= 50.0]
        dt_lo_50 = [e for e in ex_twlo["dt_low_events"] if e["prob_pct"] >= 50.0]
        self.assertGreaterEqual(len(ut_hi_50), 4)
        self.assertGreaterEqual(len(ut_lo_50), 2)
        self.assertGreaterEqual(len(dt_lo_50), 1)

        # Verify intrabar trigger price bounds:
        # - For Pivot Highs: low <= intrabar_trigger_price <= high (and triggers before high on wide bars)
        # - For Pivot Lows : low <= intrabar_trigger_price <= high (and triggers above low on wide bars)
        for e in ut_hi_50:
            self.assertIn("intrabar_trigger_price", e)
            self.assertIn("trigger_prices_by_thr", e)
            self.assertGreaterEqual(e["intrabar_trigger_price"], e["low"] - 0.01)
            self.assertLessEqual(e["intrabar_trigger_price"], e["high"] + 0.01)
        self.assertTrue(any(e["intrabar_trigger_price"] < e["high"] for e in ut_hi_50))

        for e in ut_lo_50:
            self.assertIn("intrabar_trigger_price", e)
            self.assertIn("trigger_prices_by_thr", e)
            self.assertGreaterEqual(e["intrabar_trigger_price"], e["low"] - 0.01)
            self.assertLessEqual(e["intrabar_trigger_price"], e["high"] + 0.01)
        self.assertTrue(any(e["intrabar_trigger_price"] > e["low"] for e in ut_lo_50))

        r_mrna = self.client.get("/api/chart?symbol=MRNA&history=1y")
        self.assertEqual(r_mrna.status_code, 200)
        ex_mrna = r_mrna.get_json()["exhaustion"]
        dt_hi_50 = [e for e in ex_mrna["dt_high_events"] if e["prob_pct"] >= 50.0]
        self.assertGreaterEqual(len(dt_hi_50), 1)

    def test_annotations_save_and_load(self):
        sample_drawings = [{"type": "hline", "price": 125.5, "color": "#38bdf8"}]
        r_post = self.client.post(
            "/api/annotations",
            data=json.dumps({"symbol": "RATIO:XBI|SPY", "drawings": sample_drawings}),
            content_type="application/json",
        )
        self.assertEqual(r_post.status_code, 200)

        r_get = self.client.get("/api/annotations?symbol=RATIO:XBI|SPY")
        self.assertEqual(r_get.status_code, 200)
        self.assertEqual(len(r_get.get_json()["drawings"]), 1)

    def test_reload_dataset_and_causal_pivot_extraction(self):
        import numpy as np
        import pandas as pd
        import daily_update
        import datastore

        # 1. Verify RSP and SPDR ETFs are in datastore.app_critical_etfs()
        crit = datastore.app_critical_etfs()
        for sym in ("SPY", "QQQ", "RSP", "IWM", "XBI", "SMH", "XLK", "XLE"):
            self.assertIn(sym, crit)

        # 2. Verify daily_update covers port 8789 and all 10 pivot models (4 V3 + 4 V4 + 2 Major Reversal)
        ports = [p for p, _ in daily_update.TARGET_SERVERS]
        self.assertIn(8789, ports)
        self.assertEqual(len(daily_update.PIVOT_MODEL_PATHS), 10)

        # 3. Verify /api/reload_dataset endpoint works
        r_rel = self.client.post("/api/reload_dataset")
        self.assertEqual(r_rel.status_code, 200)
        rel_json = r_rel.get_json()
        self.assertEqual(rel_json["status"], "reloaded")
        self.assertEqual(len(rel_json["pivot_models_loaded"]), 6)

        # 4. Verify _extract_snapped_pivot_events is strictly causal (future bars cannot suppress bar t)
        dates = pd.date_range("2026-01-01", periods=10, freq="B")
        sub_t = pd.DataFrame(
            {
                "high": [100.0, 101.0, 102.0, 104.0, 106.0, 120.0, 125.0, 122.0, 121.0, 120.0],
                "low": [98.0, 99.0, 100.0, 102.0, 104.0, 105.0, 118.0, 117.0, 116.0, 115.0],
                "adr20": [2.0] * 10,
                "rsi14_high": [65.0, 68.0, 70.0, 74.0, 78.0, 85.0, 88.0, 75.0, 72.0, 70.0],
                "rsi14_low": [45.0] * 10,
            },
            index=dates,
        )
        probs = np.array([0.1, 0.1, 0.1, 0.1, 0.55, 0.1, 0.1, 0.1, 0.1, 0.1])
        mask = np.array([True] * 10)
        # Truncated at index 4 (bar 4 is live rightmost bar) vs full 10 bars (where bar 5 & 6 jump to 120, 125)
        ev_live = serve_watchlist._extract_snapped_pivot_events(sub_t.iloc[:5], probs[:5], probs[:5], probs[:5], mask[:5], True, "ut_high")
        ev_full = serve_watchlist._extract_snapped_pivot_events(sub_t, probs, probs, probs, mask, True, "ut_high")
        self.assertEqual(len(ev_live), 1)
        self.assertEqual(ev_live[0]["date"], ev_full[0]["date"])
        self.assertEqual(ev_live[0]["prob_pct"], ev_full[0]["prob_pct"])

    def test_piecewise_inverse_wilder_rsi_and_intrabar_evaluation(self):
        import numpy as np
        import pandas as pd
        import datastore
        import indicators
        import rsi_extremes
        import train_all_pivot_models as tap

        def exact_wilder_rsi(series_c: pd.Series, length: int) -> pd.Series:
            chg = series_c.astype(float).diff()
            u = chg.clip(lower=0.0).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
            d = (-chg).clip(lower=0.0).ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
            return 100.0 - 100.0 / (1.0 + u / d)

        # Build a price series that crosses deep oversold (< 15) and deep overbought (> 85)
        # so both RSI[t-1] <= R and RSI[t-1] > R regimes are exercised for every target R.
        idx = pd.date_range("2025-01-01", periods=80, freq="B")
        vals = [100.0]
        for i in range(1, 80):
            if i < 20:
                vals.append(vals[-1] * (1.035 if i % 4 != 0 else 0.992))  # surge to RSI > 85
            elif i < 45:
                vals.append(vals[-1] * (0.962 if i % 5 != 0 else 1.008))  # plunge to RSI < 15
            elif i < 65:
                vals.append(vals[-1] * (1.032 if i % 4 != 0 else 0.990))  # second surge > 80
            else:
                vals.append(vals[-1] * (0.968 if i % 4 != 0 else 1.005))  # second plunge < 20
        close_s = pd.Series(vals, index=idx, dtype=float)

        for length in (14, 9, 5):
            base_rsi = exact_wilder_rsi(close_s, length)
            prev_rsi = base_rsi.shift(1)
            for target_lvl in (20.0, 25.0, 30.0, 50.0, 70.0, 75.0, 80.0):
                p_ind = indicators.rsi_trigger_price(close_s, target_lvl, length=length)
                p_os = rsi_extremes.os_trigger_price(close_s, target_lvl, length=length)
                p_ob = rsi_extremes.ob_trigger_price(close_s, target_lvl, length=length)

                # Warmup bars must be NaN
                self.assertTrue(p_ind.iloc[:length].isna().all())
                np.testing.assert_allclose(p_ind.iloc[length:].to_numpy(), p_os.iloc[length:].to_numpy(), rtol=0, atol=1e-12)
                np.testing.assert_allclose(p_ind.iloc[length:].to_numpy(), p_ob.iloc[length:].to_numpy(), rtol=0, atol=1e-12)

                # Ensure both regimes (RSI[t-1] <= R and RSI[t-1] > R) are present
                valid_prev = prev_rsi.iloc[length + 1 :]
                self.assertTrue((valid_prev <= target_lvl).any(), f"Missing RSI[t-1] <= {target_lvl} regime for len={length}")
                self.assertTrue((valid_prev > target_lvl).any(), f"Missing RSI[t-1] > {target_lvl} regime for len={length}")

                # Round-trip check at every bar t >= length + 1:
                for t in range(length + 1, len(close_s)):
                    c_mod = close_s.iloc[: t + 1].copy()
                    c_mod.iloc[t] = p_ind.iloc[t]
                    rsi_at_target = float(exact_wilder_rsi(c_mod, length).iloc[t])
                    self.assertLess(
                        abs(rsi_at_target - target_lvl),
                        1e-9,
                        f"Round-trip failed at t={t}, len={length}, target={target_lvl}: got {rsi_at_target}",
                    )

            # Causality check: truncating future bars never alters trigger price at bar t
            p_full = indicators.rsi_trigger_price(close_s, 75.0, length=length)
            p_trunc = indicators.rsi_trigger_price(close_s.iloc[:40], 75.0, length=length)
            np.testing.assert_allclose(
                p_full.iloc[length:40].to_numpy(),
                p_trunc.iloc[length:40].to_numpy(),
                rtol=0,
                atol=1e-12,
            )

        # Verify exact intrabar Wilder RSI evaluation on straddling bars vs linear interpolation
        df_twlo = datastore.load_bars("TWLO")
        self.assertIsNotNone(df_twlo)
        df_sub = df_twlo.tail(160).copy()
        b_feat = tap.compute_all_pivot_features(df_sub)
        sub_rma = serve_watchlist._ensure_causal_rma_state(df_sub, b_feat.tail(60).copy())

        # Pick a bar that straddles prev_close (low < prev_close < high)
        straddle_mask = (sub_rma["low"] < sub_rma["prev_close"]) & (sub_rma["high"] > sub_rma["prev_close"])
        self.assertTrue(straddle_mask.any())
        pos_idx = int(np.flatnonzero(straddle_mask.to_numpy())[-1])
        bar_dt = sub_rma.index[pos_idx]
        full_loc = df_sub.index.get_loc(bar_dt)

        lo_v = float(sub_rma["low"].iloc[pos_idx])
        hi_v = float(sub_rma["high"].iloc[pos_idx])
        grid_p = np.linspace(lo_v, hi_v, 21)
        big_test = pd.concat([sub_rma.iloc[[pos_idx]]] * 21, ignore_index=True)

        for period in (14, 9, 5):
            rsi_vec = serve_watchlist._eval_intrabar_rsi_vec(grid_p, big_test, period, np.zeros(21))
            # Compare against exact bar-by-bar Wilder RSI when close[t] is set to each candidate price
            for k, p_cand in enumerate(grid_p):
                c_copy = df_sub["close"].iloc[: full_loc + 1].astype(float).copy()
                c_copy.iloc[-1] = float(p_cand)
                chg = c_copy.diff()
                ag = float(chg.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().iloc[-1])
                al = float((-chg.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().iloc[-1])
                expected_rsi = 100.0 - (100.0 / (1.0 + ag / (al + 1e-9)))
                self.assertLess(abs(float(rsi_vec[k]) - expected_rsi), 1e-9)

        # Verify compute_universal_exhaustion includes exact ob75_target_price and os25_target_price
        ex_out = serve_watchlist.compute_universal_exhaustion(df_sub, df_sub.tail(60), 80.0)
        self.assertIn("ob75_target_price", ex_out)
        self.assertIn("os25_target_price", ex_out)
        self.assertIsNotNone(ex_out["ob75_target_price"])
        self.assertIsNotNone(ex_out["os25_target_price"])
        self.assertGreater(ex_out["ob75_target_price"], ex_out["os25_target_price"])
        for tgt_lvl, tgt_key in ((75.0, "ob75_target_price"), (25.0, "os25_target_price")):
            c_last = df_sub["close"].astype(float).copy()
            c_last.iloc[-1] = float(ex_out[tgt_key])
            rsi_last = float(exact_wilder_rsi(c_last, 14).iloc[-1])
            self.assertLess(abs(rsi_last - tgt_lvl), 1e-9)

        # Edge cases: Series with RangeIndex, ndarray levels, out-of-domain levels (<=0 or >=100), and rsi_extremes.fires
        p_scalar = indicators.rsi_trigger_price(close_s, 75.0, length=14)
        p_range_ser = indicators.rsi_trigger_price(close_s, pd.Series([75.0] * len(close_s)), length=14)
        p_ndarray = indicators.rsi_trigger_price(close_s, np.full(len(close_s), 75.0), length=14)
        np.testing.assert_allclose(p_scalar.iloc[14:].to_numpy(), p_range_ser.iloc[14:].to_numpy(), rtol=0, atol=1e-12)
        np.testing.assert_allclose(p_scalar.iloc[14:].to_numpy(), p_ndarray.iloc[14:].to_numpy(), rtol=0, atol=1e-12)
        self.assertTrue(indicators.rsi_trigger_price(close_s, 0.0, length=14).isna().all())
        self.assertTrue(indicators.rsi_trigger_price(close_s, 100.0, length=14).isna().all())
        self.assertTrue(rsi_extremes.os_trigger_price(close_s, 0.0, length=14).isna().all())
        self.assertTrue(rsi_extremes.ob_trigger_price(close_s, 100.0, length=14).isna().all())
        _, p_fire_long, _ = rsi_extremes.fires(df_twlo.tail(250), "long")
        _, p_fire_short, _ = rsi_extremes.fires(df_twlo.tail(250), "short")
        self.assertTrue(p_fire_long.notna().any())
        self.assertTrue(p_fire_short.notna().any())

        # Verify 2-bar snapped stall events (date != trigger_date) align causal t-1 RMA state to target_pos (date)
        ex_252 = serve_watchlist.compute_universal_exhaustion(df_twlo, df_twlo.tail(252), 80.0)
        snapped_evs = [e for e in ex_252["ut_high_events"] if e.get("trigger_date") and e["date"] != e["trigger_date"]]
        self.assertGreaterEqual(len(snapped_evs), 1)
        for sev in snapped_evs:
            self.assertGreaterEqual(sev["intrabar_trigger_price"], sev["low"] - 0.01)
            self.assertLessEqual(sev["intrabar_trigger_price"], sev["high"] + 0.01)

    def test_v3_vs_v4_model_selector_and_threshold_intrabar_trigger_monotonicity(self):
        # 1. Verify UI selector and interpolation helpers exist in HTML
        resp_html = self.client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        html = resp_html.get_data(as_text=True)
        self.assertIn("cfg_pivot_model_ver", html)
        self.assertIn("onPivotModelVerChange()", html)
        self.assertIn("resolvePivotTriggerPrice", html)
        self.assertIn("updateIntrabarTriggerRow", html)

        # 2. Verify both V3 and V4 model files exist on disk (V3 preserved untouched, V4 added alongside)
        for p_v3, p_v4 in [
            (serve_watchlist.UPTREND_PIVOT_MODEL_PATH, serve_watchlist.UPTREND_PIVOT_MODEL_V4_PATH),
            (serve_watchlist.UPTREND_PIVOT_LOW_MODEL_PATH, serve_watchlist.UPTREND_PIVOT_LOW_MODEL_V4_PATH),
            (serve_watchlist.DOWNTREND_PIVOT_HIGH_MODEL_PATH, serve_watchlist.DOWNTREND_PIVOT_HIGH_MODEL_V4_PATH),
            (serve_watchlist.DOWNTREND_PIVOT_LOW_MODEL_PATH, serve_watchlist.DOWNTREND_PIVOT_LOW_MODEL_V4_PATH),
        ]:
            self.assertTrue(p_v3.exists(), f"Missing preserved V3 model {p_v3}")
            self.assertTrue(p_v4.exists(), f"Missing V4 model {p_v4}")

        m_v3 = serve_watchlist.get_all_pivot_models("v3")
        m_v4 = serve_watchlist.get_all_pivot_models("v4")
        self.assertEqual(set(m_v3.keys()), {"ut_high", "ut_low", "dt_high", "dt_low", "maj_ut_top", "maj_dt_low"})
        self.assertEqual(set(m_v4.keys()), {"ut_high", "ut_low", "dt_high", "dt_low", "maj_ut_top", "maj_dt_low"})
        self.assertTrue(serve_watchlist.MAJOR_UT_TOP_MODEL_PATH.exists())
        self.assertTrue(serve_watchlist.MAJOR_DT_BOTTOM_MODEL_PATH.exists())
        self.assertIn("cfg_major_rev_markers", html)
        self.assertIn("piv_maj_ut_top_val", html)
        self.assertIn("piv_maj_dt_low_val", html)
        for k in ("ut_high", "ut_low", "dt_high", "dt_low", "maj_ut_top", "maj_dt_low"):
            self.assertEqual(m_v4[k].get("version"), "4.0")
            self.assertIn("lgb_a_plus", m_v4[k])
            self.assertIn("xgb_a_plus", m_v4[k])
            self.assertIn("iso_calibrator", m_v4[k])

        # 3. Query /api/chart on TWLO with model_ver=v3 vs model_ver=v4
        r_v3 = self.client.get("/api/chart?symbol=TWLO&history=2y&model_ver=v3")
        r_v4 = self.client.get("/api/chart?symbol=TWLO&history=2y&model_ver=v4")
        self.assertEqual(r_v3.status_code, 200)
        self.assertEqual(r_v4.status_code, 200)
        ex_v3 = r_v3.get_json()["exhaustion"]
        ex_v4 = r_v4.get_json()["exhaustion"]
        self.assertEqual(ex_v3["model_ver"], "v3")
        self.assertEqual(ex_v4["model_ver"], "v4")
        self.assertIn("maj_ut_top_events", ex_v4)
        self.assertIn("maj_dt_low_events", ex_v4)
        self.assertIn("maj_ut_top", ex_v4["pivots_current"])
        self.assertIn("maj_dt_low", ex_v4["pivots_current"])
        self.assertGreaterEqual(len(ex_v4["maj_ut_top_events"]) + len(ex_v4["maj_dt_low_events"]), 1)

        # V3 and V4 must produce distinct probability series on TWLO
        s_v3 = [pt["ut_high"] for pt in ex_v3["series"]]
        s_v4 = [pt["ut_high"] for pt in ex_v4["series"]]
        self.assertEqual(len(s_v3), len(s_v4))
        self.assertNotEqual(s_v3, s_v4)

        # 4. Verify strict intrabar trigger price monotonicity across thresholds (35% vs 50% vs 65%)
        for ex in (ex_v3, ex_v4):
            hi_evs_65 = [
                e
                for e in (ex["ut_high_events"] + ex["dt_high_events"] + ex.get("maj_ut_top_events", []))
                if e["prob_pct"] >= 65.0 and (e["high"] - e["low"]) >= 0.50
            ]
            lo_evs_65 = [
                e
                for e in (ex["ut_low_events"] + ex["dt_low_events"] + ex.get("maj_dt_low_events", []))
                if e["prob_pct"] >= 65.0 and (e["high"] - e["low"]) >= 0.50
            ]
            self.assertGreaterEqual(len(hi_evs_65), 1)
            self.assertGreaterEqual(len(lo_evs_65), 1)

            for e in hi_evs_65:
                by_t = e["trigger_prices_by_thr"]
                self.assertIn("35", by_t)
                self.assertIn("50", by_t)
                self.assertIn("65", by_t)
                self.assertLess(by_t["35"], by_t["50"], f"High pivot {e['date']} 35% must trigger below 50%: {by_t}")
                self.assertLess(by_t["50"], by_t["65"], f"High pivot {e['date']} 50% must trigger below 65%: {by_t}")
                self.assertLessEqual(by_t["65"], e["high"] + 1e-6)
                self.assertGreaterEqual(by_t["35"], e["low"] - 1e-6)

            for e in lo_evs_65:
                by_t = e["trigger_prices_by_thr"]
                self.assertIn("35", by_t)
                self.assertIn("50", by_t)
                self.assertIn("65", by_t)
                self.assertGreater(by_t["35"], by_t["50"], f"Low pivot {e['date']} 35% must trigger above 50%: {by_t}")
                self.assertGreater(by_t["50"], by_t["65"], f"Low pivot {e['date']} 50% must trigger above 65%: {by_t}")
                self.assertGreaterEqual(by_t["65"], e["low"] - 1e-6)
                self.assertLessEqual(by_t["35"], e["high"] + 1e-6)

    def test_tws_developing_daily_bar_poller_and_realtime_pivot_alerts(self):
        # 1. Verify UI toggle and alert banner elements exist in HTML
        resp_html = self.client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        html = resp_html.get_data(as_text=True)
        self.assertIn("cfg_tws_live_poll", html)
        self.assertIn("tws_poll_status_badge", html)
        self.assertIn("tws_pivot_alert_bar", html)
        self.assertIn("toggleTwsLivePolling", html)
        self.assertIn("triggerTwsPollNow", html)
        self.assertIn("toggleHideTwsAlerts", html)
        self.assertIn("btn_toggle_tws_alerts", html)
        self.assertIn("fitYAxisToVisibleBars", html)
        self.assertIn("autoscaleInfoProvider", html)

        # 2. Verify TWS pacing interval calculation and failure backoff
        iv_10 = serve_watchlist.compute_tws_poll_interval(10, 0)
        iv_28 = serve_watchlist.compute_tws_poll_interval(28, 0)
        iv_80 = serve_watchlist.compute_tws_poll_interval(80, 0)
        iv_backoff = serve_watchlist.compute_tws_poll_interval(28, 2)
        self.assertGreaterEqual(iv_10, 10.0)
        self.assertGreater(iv_28, iv_10)
        self.assertGreater(iv_80, iv_28)
        self.assertGreater(iv_backoff, iv_28)
        self.assertLessEqual(iv_backoff, 60.0)

        # 3. Simulate a developing daily bar poll cycle with a strong climax spike on NVDA
        import datastore
        import pandas as pd

        df_nvda = datastore.load_bars("NVDA")
        self.assertIsNotNone(df_nvda)
        last_close = float(df_nvda["close"].iloc[-1])
        next_date = (df_nvda.index[-1] + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        try:
            with serve_watchlist._TWS_LOCK:
                serve_watchlist._TWS_POLLING_ENABLED = True
                serve_watchlist._TWS_PORTFOLIO_DEV_BARS.clear()
                serve_watchlist._TWS_PIVOT_SCORES.clear()
                serve_watchlist._TWS_ALERTS.clear()
                serve_watchlist._TWS_ALERTED_KEYS.clear()

            sim_bars_1 = {
                "NVDA": {
                    "symbol": "NVDA",
                    "date": next_date,
                    "open": round(last_close * 1.03, 4),
                    "high": round(last_close * 1.24, 4),
                    "low": round(last_close * 1.02, 4),
                    "close": round(last_close * 1.11, 4),
                    "volume": 12_500_000.0,
                    "prev_close": last_close,
                    "source": "tws_sim",
                }
            }
            payload_1 = serve_watchlist.execute_portfolio_tws_poll_cycle(
                threshold=10.0,
                model_ver="v3",
                simulate_tws_bars=sim_bars_1,
            )
            self.assertIn("NVDA", payload_1["developing_bars"])
            self.assertIn("NVDA", payload_1["pivot_scores"])
            piv_nvda = payload_1["pivot_scores"]["NVDA"]
            self.assertIn("scores", piv_nvda)
            self.assertEqual(
                set(piv_nvda["scores"].keys()),
                {"ut_high", "ut_low", "dt_high", "dt_low", "maj_ut_top", "maj_dt_low"},
            )
            self.assertGreaterEqual(len(payload_1["alerts"]), 1)

            # 4. Verify monotonic intraday High/Low/Volume preservation across subsequent ticks
            sim_bars_2 = {
                "NVDA": {
                    "symbol": "NVDA",
                    "date": next_date,
                    "open": round(last_close * 1.03, 4),
                    "high": round(last_close * 1.15, 4),  # lower than prior high 1.24x -> must keep 1.24x
                    "low": round(last_close * 1.01, 4),   # new intraday low -> must update to 1.01x
                    "close": round(last_close * 1.14, 4),
                    "volume": 14_000_000.0,
                    "prev_close": last_close,
                    "source": "tws_sim",
                }
            }
            payload_2 = serve_watchlist.execute_portfolio_tws_poll_cycle(
                threshold=10.0,
                model_ver="v3",
                simulate_tws_bars=sim_bars_2,
            )
            dev_nvda = payload_2["developing_bars"]["NVDA"]
            self.assertAlmostEqual(dev_nvda["high"], round(last_close * 1.24, 4), places=3)
            self.assertAlmostEqual(dev_nvda["low"], round(last_close * 1.01, 4), places=3)
            self.assertEqual(dev_nvda["volume"], 14_000_000.0)

            # 5. Verify /api/chart fuses the developing daily bar onto NVDA when polling is enabled
            r_chart = self.client.get("/api/chart?symbol=NVDA&history=3m&model_ver=v3")
            self.assertEqual(r_chart.status_code, 200)
            chart_bars = r_chart.get_json()["bars"]
            self.assertEqual(chart_bars[-1]["time"], next_date)
            self.assertAlmostEqual(chart_bars[-1]["high"], round(last_close * 1.24, 4), places=2)

            # 6. Verify /api/tws_live_poll GET and POST clear_alerts / toggle off
            r_get = self.client.get("/api/tws_live_poll")
            self.assertEqual(r_get.status_code, 200)
            self.assertTrue(r_get.get_json()["enabled"])

            r_clr = self.client.post("/api/tws_live_poll", json={"action": "clear_alerts"})
            self.assertEqual(r_clr.status_code, 200)
            self.assertEqual(len(r_clr.get_json()["alerts"]), 0)
        finally:
            self.client.post("/api/tws_live_poll", json={"action": "toggle", "enabled": False})
            with serve_watchlist._TWS_LOCK:
                serve_watchlist._TWS_POLLING_ENABLED = False
                serve_watchlist._TWS_PORTFOLIO_DEV_BARS.clear()
                serve_watchlist._TWS_PIVOT_SCORES.clear()
                serve_watchlist._TWS_ALERTS.clear()
                serve_watchlist._TWS_ALERTED_KEYS.clear()

    def test_si_intraday_models_and_watchlist_chart_wiring(self):
        import nq_ml_engine

        # 1. Verify dedicated SI model bundle and 15m/1h/4h scored parquets exist on disk
        self.assertTrue(nq_ml_engine.SI_MODELS_PATH.exists(), "Missing data/models/si_intraday_models.pkl")
        for tf in ("15m", "1h", "4h"):
            df_si = nq_ml_engine.get_cached_nq_scored_df(tf, symbol="SI=F")
            self.assertIsNotNone(df_si, f"Missing SI {tf} scored dataframe")
            self.assertGreater(len(df_si), 1000)

        # 2. Verify /api/chart?symbol=SI=F&interval=15m serves SI 15m intraday bars, pivot markers, and $0.005-tick trade plan
        resp_15m = self.client.get("/api/chart?symbol=SI%3DF&interval=15m&history=3m")
        self.assertEqual(resp_15m.status_code, 200)
        data_15m = resp_15m.get_json()
        self.assertTrue(data_15m["is_intraday"])
        self.assertEqual(data_15m["interval"], "15m")
        self.assertEqual(data_15m["exhaustion"]["model_ver"], "si_15m")
        self.assertIn("SI 15M", data_15m["exhaustion"]["anchor_mode"])
        self.assertGreater(len(data_15m["bars"]), 50)
        plan = data_15m.get("active_trade_plan") or {}
        self.assertEqual(plan.get("symbol"), "SI=F")
        self.assertIn("SI [15M]", plan.get("action_title", ""))

        # 3. Verify /api/chart?symbol=SI=F&interval=1d includes nq_intraday multi-TF summary for SI=F
        resp_1d = self.client.get("/api/chart?symbol=SI%3DF&interval=1d&history=6m")
        self.assertEqual(resp_1d.status_code, 200)
        data_1d = resp_1d.get_json()
        self.assertIsNotNone(data_1d.get("nq_intraday"))
        self.assertEqual(data_1d["nq_intraday"].get("symbol"), "SI=F")
        self.assertIn("15m", data_1d["nq_intraday"].get("timeframes", {}))
        self.assertIn("1h", data_1d["nq_intraday"].get("timeframes", {}))
        self.assertIn("4h", data_1d["nq_intraday"].get("timeframes", {}))

        # 4. Verify SI-F / SI / SIL-F / SIL / MSI normalization in parse_asset_id and /api/catalog
        self.assertEqual(serve_watchlist.parse_asset_id("SI-F")["id"], "SI=F")
        self.assertEqual(serve_watchlist.parse_asset_id("SI")["id"], "SI=F")
        self.assertEqual(serve_watchlist.parse_asset_id("SIL-F")["id"], "SIL=F")
        self.assertEqual(serve_watchlist.parse_asset_id("SIL")["id"], "SIL=F")
        self.assertEqual(serve_watchlist.parse_asset_id("MSI")["id"], "SIL=F")
        r_cat = self.client.get("/api/catalog?q=SI-F&type=stock")
        self.assertEqual(r_cat.status_code, 200)
        stocks = r_cat.get_json().get("stocks", [])
        self.assertTrue(any(it.get("id") == "SI=F" for it in stocks))

    def test_nq_wickless_model_toggle_and_at_extreme_trade_plans(self):
        # 1. Query Current (with wick & rejection) model on NQ 15m
        resp_curr = self.client.get("/api/chart?symbol=NQ%3DF&interval=15m&history=3m&model_ver=current")
        self.assertEqual(resp_curr.status_code, 200)
        d_curr = resp_curr.get_json()
        exh_curr = d_curr.get("exhaustion", {})
        self.assertEqual(exh_curr.get("model_mode"), "current")
        self.assertFalse(exh_curr.get("is_wickless", True))
        plan_curr = d_curr.get("active_trade_plan") or {}
        self.assertFalse(plan_curr.get("is_wickless", True))

        # 2. Query ⚡ Wickless (intrabar extreme touch / 0 wick lag) model on NQ 15m
        resp_wl = self.client.get("/api/chart?symbol=NQ%3DF&interval=15m&history=3m&model_ver=wickless")
        self.assertEqual(resp_wl.status_code, 200)
        d_wl = resp_wl.get_json()
        exh_wl = d_wl.get("exhaustion", {})
        self.assertEqual(exh_wl.get("model_mode"), "wickless")
        self.assertTrue(exh_wl.get("is_wickless", False))
        self.assertIn("wickless", exh_wl.get("model_ver", ""))
        plan_wl = d_wl.get("active_trade_plan") or {}
        self.assertTrue(plan_wl.get("is_wickless", False))
        self.assertIn("Wickless", plan_wl.get("action_title", "") + plan_wl.get("entry_rule_text", ""))

        # Verify events have is_wickless flag
        for ev in exh_wl.get("ut_high_events", []):
            self.assertTrue(ev.get("is_wickless", False))
        for ev in exh_wl.get("ut_low_events", []):
            self.assertTrue(ev.get("is_wickless", False))

        # 3. Verify index HTML contains the toggle button group and option
        resp_idx = self.client.get("/")
        self.assertEqual(resp_idx.status_code, 200)
        html = resp_idx.get_data(as_text=True)
        self.assertIn('id="futures_model_mode_group"', html)
        self.assertIn('id="btn_mode_current"', html)
        self.assertIn('id="btn_mode_wickless"', html)
        self.assertIn('value="wickless"', html)

    def test_futures_wickless_models_and_email_alert_settings_rules(self):
        import nq_ml_engine
        import nq_auto_trader

        # 1. Verify all 5 futures tickers have their wickless models loaded cleanly (including major reversals)
        for sym in ("NQ=F", "GC=F", "CL=F", "BTC=F", "SI=F"):
            m = nq_ml_engine.get_cached_nq_models(symbol=sym, use_wickless=True)
            self.assertIn("15m", m)
            self.assertIn("1h", m)
            self.assertIn("4h", m)
            for tf in ("15m", "1h", "4h"):
                self.assertIn("pivot_high", m[tf])
                self.assertIn("pivot_low", m[tf])
                self.assertIn("major_top", m[tf])
                self.assertIn("major_bottom", m[tf])

        # Verify futures chart payload produces maj_ut_top_events and maj_dt_low_events
        import serve_watchlist
        payload, code = serve_watchlist._build_nq_intraday_chart_payload(
            "NQ=F", "15m", "3m", (8, 10, 20, 21), (50, 200), 32, horizon_k=8, model_ver="wickless"
        )
        self.assertEqual(code, 200)
        exh = payload["exhaustion"]
        self.assertIn("maj_ut_top_events", exh)
        self.assertIn("maj_dt_low_events", exh)
        self.assertIn("maj_ut_top", exh["pivots_current"])
        self.assertIn("maj_dt_low", exh["pivots_current"])

        # 2. Verify strict Rule 1: Non-futures symbols NEVER trigger pivot emails
        stock_alert = {
            "symbol": "AAPL",
            "timeframe": "15m",
            "direction": "LONG",
            "prob_pct": 75.0,
            "is_wickless": True,
            "trade_plan": {
                "symbol": "AAPL",
                "timeframe": "15m",
                "direction": "LONG",
                "prob_pct": 75.0,
                "is_wickless": True,
            },
        }
        res_stock = nq_auto_trader.notify_new_realtime_pivot_alert(stock_alert, force_test=True)
        self.assertIsNone(res_stock, "Non-futures symbols (stocks/ETFs) must NEVER send pivot emails")

        # 3. Verify strict Rule 2: With-wick (non-wickless) signals NEVER trigger pivot emails even for futures
        fut_wick_alert = {
            "symbol": "NQ=F",
            "timeframe": "15m",
            "direction": "LONG",
            "prob_pct": 72.0,
            "is_wickless": False,
            "trade_plan": {
                "symbol": "NQ=F",
                "timeframe": "15m",
                "direction": "LONG",
                "prob_pct": 72.0,
                "is_wickless": False,
            },
        }
        res_with_wick = nq_auto_trader.notify_new_realtime_pivot_alert(fut_wick_alert, force_test=False)
        self.assertIsNone(res_with_wick, "With-wick (non-wickless) pivots must NEVER trigger pivot email alerts")

        # 4. Verify App Setting Toggle: Turning pivot email alerts OFF suppresses emails
        nq_auto_trader.save_auto_trader_config({"pivot_email_alerts_enabled": False})
        fut_wl_alert = {
            "symbol": "GC=F",
            "timeframe": "15m",
            "direction": "SHORT",
            "prob_pct": 68.0,
            "is_wickless": True,
            "bar_time": "2026-10-16 14:00",
            "trade_plan": {
                "symbol": "GC=F",
                "timeframe": "15m",
                "direction": "SHORT",
                "prob_pct": 68.0,
                "is_wickless": True,
                "pred_mfe_atr": 2.5,
                "pred_mae_atr": 1.2,
                "pred_ratio": 2.08,
                "entry_px": 2700.5,
                "stop_px": 2708.0,
                "target1_px": 2685.0,
                "target2_px": 2670.0,
                "time_exit_label": "8 bars (2h)",
            },
        }
        res_disabled = nq_auto_trader.notify_new_realtime_pivot_alert(fut_wl_alert, force_test=True)
        self.assertIsNone(res_disabled, "Emails must be suppressed when pivot_email_alerts_enabled is False")

        # 5. Turning pivot email alerts back ON allows sending for valid future wickless signal
        nq_auto_trader.save_auto_trader_config({"pivot_email_alerts_enabled": True, "gmail_enabled": True})
        cfg_now = nq_auto_trader.load_auto_trader_config()
        self.assertTrue(cfg_now["pivot_email_alerts_enabled"])

        # 6. Verify HTML contains the email toggle in settings_bar
        resp_idx = self.client.get("/")
        html = resp_idx.get_data(as_text=True)
        self.assertIn("cfg_futures_pivot_email", html)
        self.assertIn("toggleFuturesPivotEmail", html)

    def test_live_bar_major_reversals_evaluation_and_alerts(self):
        import nq_ml_engine

        # Verify that a live developing bar correctly scores major_top and major_bottom in real-time
        dev_bar = {
            "open": 20500.0,
            "high": 21200.0,
            "low": 20450.0,
            "close": 21180.0,
            "volume": 15000,
            "date": "2026-10-16 18:20",
            "is_intraday_bar": True,
            "source": "TWS-Live",
        }

        rt = nq_ml_engine.evaluate_nq_realtime_multi_tf(
            live_bar=dev_bar,
            threshold_pct=40.0,
            horizon_k=8,
            symbol="NQ=F",
            use_wickless=True,
        )

        self.assertIn("timeframes", rt)
        for tf in ("15m", "1h", "4h"):
            self.assertIn(tf, rt["timeframes"])
            tf_data = rt["timeframes"][tf]
            self.assertIn("curr_major_top_pct", tf_data)
            self.assertIn("curr_major_bottom_pct", tf_data)
            self.assertIn("prob_major_top_pct", tf_data)
            self.assertIn("prob_major_bottom_pct", tf_data)

        # Check alerts generated for live bar
        alerts = rt.get("alerts", [])
        maj_alerts = [a for a in alerts if a.get("pivot_type") in ("maj_ut_top", "maj_dt_low")]
        self.assertGreaterEqual(len(maj_alerts), 1)
        for ma in maj_alerts:
            self.assertIn("timeframe", ma)
            self.assertIn("prob_pct", ma)
            self.assertTrue(ma["is_wickless"])

    def test_chart_endpoint_5m_futures(self):
        resp = self.client.get("/api/chart?symbol=NQ=F&interval=5m")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("bars", data)
        self.assertGreater(len(data["bars"]), 50)
        self.assertEqual(data.get("interval"), "5m")
        self.assertIn("exhaustion", data)
        self.assertIn("nq_intraday", data)
        self.assertIn("active_trade_plan", data)
        # Verify 5m bars have timestamp spacing and OHLCV
        first_bar = data["bars"][0]
        self.assertIn("time", first_bar)
        self.assertIn("open", first_bar)
        self.assertIn("close", first_bar)

    def test_auto_trader_email_filter_config(self):
        import nq_auto_trader
        # Verify /api/nq_auto_trader reports auto-trader execution removed
        resp = self.client.get("/api/nq_auto_trader")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("ok"))
        st = data.get("status", {})
        self.assertFalse(st.get("enabled"))
        self.assertFalse(st.get("live_mode"))

        # Test notify_new_realtime_pivot_alert filters appropriately
        cfg = nq_auto_trader.load_auto_trader_config()
        cfg["gmail_enabled"] = True
        cfg["futures_model_mode"] = "wickless"
        cfg["pivot_email_alerts_enabled"] = True
        cfg["pivot_email_tickers"] = ["GC=F", "NQ=F"]
        cfg["pivot_email_timeframes"] = ["5m", "1h"]

        # Unselected ticker CL=F -> returns None (filtered out)
        cl_alert = {"symbol": "CL=F", "timeframe": "5m", "pivot_type": "ut_high", "prob_pct": 75.0, "is_wickless": True}
        res_cl = nq_auto_trader.notify_new_realtime_pivot_alert(cl_alert, cfg, force_test=True)
        self.assertIsNone(res_cl)

        # Unselected timeframe 15m for NQ=F -> returns None (filtered out)
        nq_15m_alert = {"symbol": "NQ=F", "timeframe": "15m", "pivot_type": "ut_high", "prob_pct": 75.0, "is_wickless": True}
        res_nq15 = nq_auto_trader.notify_new_realtime_pivot_alert(nq_15m_alert, cfg, force_test=True)
        self.assertIsNone(res_nq15)

        # Selected ticker GC=F and selected timeframe 5m -> passes filter, attempts delivery
        import time
        gc_5m_alert = {
            "symbol": "GC=F",
            "timeframe": "5m",
            "pivot_type": "ut_high",
            "prob_pct": 75.0,
            "is_wickless": True,
            "bar_time": f"2026-10-16 test_{time.time()}",
        }
        res_gc = nq_auto_trader.notify_new_realtime_pivot_alert(gc_5m_alert, cfg, force_test=True)
        self.assertIsNotNone(res_gc)
        self.assertIn("GC=F", str(res_gc))

    def test_user_selected_futures_model_mode_poller_and_email_sync(self):
        """Verifies that selecting the wickless model causes poller alerts and email alerts to strictly use that model."""
        import serve_watchlist
        import nq_auto_trader
        import time

        # 1. User selects Wickless model mode
        resp_wl = self.client.post("/api/tws_live_poll", json={"action": "set", "futures_model_mode": "wickless"})
        self.assertEqual(resp_wl.status_code, 200)
        data_wl = resp_wl.get_json()
        self.assertTrue(data_wl["status"]["use_wickless"])
        self.assertEqual(data_wl["status"]["futures_model_mode"], "wickless")

        # Verify poller cycle with use_wickless=True emits wickless alerts
        sim_bars = {
            "BTC=F": {"open": 81000.0, "high": 81800.0, "low": 80800.0, "close": 81500.0, "volume": 10000.0, "date": "2026-10-16"}
        }
        cycle_wl = serve_watchlist.execute_portfolio_tws_poll_cycle(
            threshold_pct=35.0,
            simulate_tws_bars=sim_bars,
            use_wickless=True,
        )
        wl_alerts = [a for a in cycle_wl["new_alerts"] if a.get("symbol") == "BTC=F" and a.get("timeframe") != "1D"]
        self.assertTrue(len(wl_alerts) > 0)
        for al in wl_alerts:
            self.assertTrue(al.get("is_wickless"), f"Alert {al} must be wickless when wickless model is selected")
            if "maj_" not in al.get("model_key", ""):
                self.assertIn("wickless", al.get("model_key", "").lower())

        # Verify email alerts accept wickless alert when wickless model is active
        cfg_wl = {"gmail_enabled": True, "pivot_email_alerts_enabled": True, "futures_model_mode": "wickless", "pivot_email_tickers": ["BTC=F"], "pivot_email_timeframes": ["5m", "15m", "1h", "4h"]}
        sample_wl_al = dict(wl_alerts[0])
        sample_wl_al["bar_time"] = f"2026-10-16 wl_test_{time.time()}"
        res_mail_wl = nq_auto_trader.notify_new_realtime_pivot_alert(sample_wl_al, cfg=cfg_wl, force_test=True)
        self.assertIsNotNone(res_mail_wl, "Wickless alert must trigger email when user selected wickless model")

        # 2. Verify non-wickless alert is rejected when user selected wickless model
        sample_curr_al = dict(sample_wl_al)
        sample_curr_al["is_wickless"] = False
        sample_curr_al["bar_time"] = f"2026-10-16 curr_test_{time.time()}"
        res_mail_rejected = nq_auto_trader.notify_new_realtime_pivot_alert(sample_curr_al, cfg=cfg_wl, force_test=True)
        self.assertIsNone(res_mail_rejected, "Non-wickless alert must be rejected when user selected wickless model")

        # 3. User selects Current (with-wick) model mode
        resp_curr = self.client.post("/api/tws_live_poll", json={"action": "set", "futures_model_mode": "current"})
        self.assertEqual(resp_curr.status_code, 200)
        data_curr = resp_curr.get_json()
        self.assertFalse(data_curr["status"]["use_wickless"])
        self.assertEqual(data_curr["status"]["futures_model_mode"], "current")

        cycle_curr = serve_watchlist.execute_portfolio_tws_poll_cycle(
            threshold_pct=35.0,
            simulate_tws_bars=sim_bars,
            use_wickless=False,
        )
        curr_alerts = [a for a in cycle_curr["new_alerts"] if a.get("symbol") == "BTC=F" and a.get("timeframe")]
        for al in curr_alerts:
            self.assertFalse(al.get("is_wickless"), f"Alert {al} must not be wickless when current model is selected")

    def test_stock_pivot_email_alerts_setting_and_dispatch(self):
        """Verifies that stock pivot email alerts can be configured in settings and dispatched via Gmail."""
        # 1. Update config via save_auto_trader_config and /api/chart_settings
        nq_auto_trader.save_auto_trader_config({
            "stock_pivot_email_alerts_enabled": True,
            "stock_pivot_email_min_prob_pct": 50.0,
            "stock_pivot_email_tickers": [],
        })
        cfg_saved = nq_auto_trader.load_auto_trader_config()
        self.assertTrue(cfg_saved["stock_pivot_email_alerts_enabled"])
        self.assertEqual(cfg_saved["stock_pivot_email_min_prob_pct"], 50.0)

        resp_set = self.client.post("/api/chart_settings", json={"stock_pivot_email": True})
        self.assertEqual(resp_set.status_code, 200)
        self.assertTrue(resp_set.get_json()["settings"]["stock_pivot_email"])

        # 2. Test stock email alert dispatch
        cfg = nq_auto_trader.load_auto_trader_config()
        cfg["gmail_enabled"] = True
        cfg["stock_pivot_email_alerts_enabled"] = True
        cfg["stock_pivot_email_min_prob_pct"] = 50.0
        cfg["stock_pivot_email_tickers"] = []

        stock_alert = {
            "symbol": "NVDA",
            "timeframe": "1D",
            "timeframe_label": "1D",
            "direction": "LONG",
            "is_high_pivot": False,
            "pivot_label": "Uptrend Pivot Low (UT Low)",
            "prob_pct": 68.5,
            "threshold_pct": 50.0,
            "entry_price": 135.50,
            "extreme_price": 133.80,
            "adr_pct": 3.8,
            "date": f"2026-10-16_stock_{time.time()}",
            "bar_time": f"2026-10-16 15:00:00 ET {time.time()}",
        }

        mail_res = nq_auto_trader.notify_new_realtime_pivot_alert(stock_alert, cfg=cfg, force_test=True)
        self.assertIsNotNone(mail_res, "Stock pivot alert must trigger email when stock_pivot_email_alerts_enabled is True")
        self.assertIn("[STOCK PIVOT ALERT]", mail_res["subject"])
        self.assertIn("NVDA [1D] LONG PIVOT", mail_res["subject"])
        self.assertIn("$135.50", mail_res["subject"])

        # 3. Suppress when stock_pivot_email_alerts_enabled is False
        cfg_off = dict(cfg)
        cfg_off["stock_pivot_email_alerts_enabled"] = False
        stock_alert_2 = dict(stock_alert)
        stock_alert_2["date"] = f"2026-10-16_stock2_{time.time()}"
        res_off = nq_auto_trader.notify_new_realtime_pivot_alert(stock_alert_2, cfg=cfg_off, force_test=True)
        self.assertIsNone(res_off, "Stock pivot email must be suppressed when stock_pivot_email_alerts_enabled is False")

        # 4. Ticker whitelist filtering for stocks
        cfg_whitelist = dict(cfg)
        cfg_whitelist["stock_pivot_email_tickers"] = ["AAPL", "MSFT"]
        stock_alert_3 = dict(stock_alert)
        stock_alert_3["date"] = f"2026-10-16_stock3_{time.time()}"
        res_rejected = nq_auto_trader.notify_new_realtime_pivot_alert(stock_alert_3, cfg=cfg_whitelist, force_test=True)
        self.assertIsNone(res_rejected, "NVDA must be rejected when not in stock_pivot_email_tickers whitelist")

        stock_alert_aapl = dict(stock_alert)
        stock_alert_aapl["symbol"] = "AAPL"
        stock_alert_aapl["date"] = f"2026-10-16_stock_aapl_{time.time()}"
        res_aapl = nq_auto_trader.notify_new_realtime_pivot_alert(stock_alert_aapl, cfg=cfg_whitelist, force_test=True)
        self.assertIsNotNone(res_aapl, "AAPL must be accepted when present in stock_pivot_email_tickers whitelist")

        # 5. Direct Test Stock Email helper
        stock_test_alert = {
            "symbol": "TSLA",
            "timeframe": "1d",
            "pivot_type": "ut_high",
            "prob_pct": 72.0,
            "bar_price": 220.0,
            "trigger_price": 218.5,
            "extreme_price": 221.0,
            "is_high_pivot": True,
            "date": f"2026-10-16_test_{time.time()}",
            "bar_time": f"2026-10-16 16:00:00 ET {time.time()}",
        }
        res_test = nq_auto_trader.notify_new_realtime_pivot_alert(stock_test_alert, cfg=cfg, force_test=True)
        self.assertIsNotNone(res_test)
        self.assertIn("[STOCK PIVOT ALERT]", res_test["subject"])

        # Clean up test state so subsequent tests have stock_pivot_email_alerts_enabled = False
        nq_auto_trader.save_auto_trader_config({"stock_pivot_email_alerts_enabled": False})

    def test_chart_settings_persistent_storage_and_restoration(self):
        """Verifies GET/POST /api/chart_settings and server-side persistence across restarts."""
        # 1. Update settings via POST
        updates = {
            "ema_spans": [9, 13, 21, 34],
            "larsson_span": 42,
            "history_window": "5y",
            "climax_thresh": 65,
            "pivot_zoom_text_visible": True,
            "per_model_thresholds": {"ut_high": 60, "ut_low": 48},
        }
        resp = self.client.post("/api/chart_settings", json=updates)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("ok"))
        st = data.get("settings", {})
        self.assertEqual(st.get("ema_spans"), [9, 13, 21, 34])
        self.assertEqual(st.get("larsson_span"), 42)
        self.assertEqual(st.get("history_window"), "5y")
        self.assertEqual(st.get("climax_thresh"), 65)
        self.assertEqual(st.get("pivot_zoom_text_visible"), True)
        self.assertEqual(st.get("per_model_thresholds", {}).get("ut_high"), 60)

        # 2. Query via GET /api/chart_settings
        get_resp = self.client.get("/api/chart_settings")
        self.assertEqual(get_resp.status_code, 200)
        get_data = get_resp.get_json()
        self.assertEqual(get_data["settings"]["larsson_span"], 42)
        self.assertEqual(get_data["settings"]["history_window"], "5y")
        self.assertEqual(get_data["settings"]["pivot_zoom_text_visible"], True)

        # 3. Verify server injects saved settings into HTML /
        html_resp = self.client.get("/")
        self.assertEqual(html_resp.status_code, 200)
        html_text = html_resp.get_data(as_text=True)
        self.assertIn("window.SERVER_CHART_SETTINGS =", html_text)
        self.assertIn('"larsson_span": 42', html_text)
        self.assertIn('"history_window": "5y"', html_text)
        self.assertIn('id="cfg_pivot_zoom_text"', html_text)

    def test_trade_simulations_and_auto_execution_removed(self):
        """Verifies trade simulations, auto-trader execution, and entry/stop/target cards are removed from the 8789 app."""
        # 1. /api/nq_auto_trader stub confirms disabled execution
        resp = self.client.get("/api/nq_auto_trader")
        self.assertEqual(resp.status_code, 200)
        st = resp.get_json().get("status", {})
        self.assertFalse(st.get("enabled"))
        self.assertFalse(st.get("live_mode"))
        self.assertIn("removed", st.get("message", "").lower())

        # 2. HTML does not contain auto trader UI box or trade simulation rule cards
        html_resp = self.client.get("/")
        html = html_resp.get_data(as_text=True)
        self.assertNotIn("id=\"nq_auto_trader_box\"", html)
        self.assertNotIn("id=\"nq_intraday_rules_box\"", html)
        self.assertIn("nq_intraday_trade_card", html)
        self.assertIn("ML Pivot Telemetry", html)

    def test_explorer_sector_theme_performance_and_drilldown(self):
        """Verifies sector & theme performance metrics, /api/emerging_board, and /api/group_stocks drilldown in 8789 app."""
        # 1. Verify /api/catalog returns enriched sectors & themes with ret_1d, ret_1w, ret_1m, ret_3m, ret_ytd, score, badge_type
        cat_resp = self.client.get("/api/catalog")
        self.assertEqual(cat_resp.status_code, 200)
        cat = cat_resp.get_json()
        self.assertIn("sectors", cat)
        self.assertIn("themes", cat)
        self.assertGreater(len(cat["sectors"]), 0)
        self.assertGreater(len(cat["themes"]), 0)

        sample_sec = cat["sectors"][0]
        self.assertIn("ret_1d", sample_sec)
        self.assertIn("ret_1w", sample_sec)
        self.assertIn("ret_1m", sample_sec)
        self.assertIn("ret_3m", sample_sec)
        self.assertIn("ret_ytd", sample_sec)
        self.assertIn("score", sample_sec)
        self.assertIn("badge_type", sample_sec)

        sample_thm = cat["themes"][0]
        self.assertIn("ret_1d", sample_thm)
        self.assertIn("ret_1w", sample_thm)
        self.assertIn("ret_1m", sample_thm)
        self.assertIn("ret_3m", sample_thm)
        self.assertIn("ret_ytd", sample_thm)
        self.assertIn("score", sample_thm)
        self.assertIn("badge_type", sample_thm)

        # 2. Verify /api/emerging_board
        eb_resp = self.client.get("/api/emerging_board")
        self.assertEqual(eb_resp.status_code, 200)
        eb = eb_resp.get_json()
        self.assertIn("emerging_themes", eb)
        self.assertIn("emerging_sectors", eb)
        self.assertIn("headwind_veto", eb)

        # 3. Verify /api/group_stocks for both sector and theme drilldown
        sec_drill_resp = self.client.get("/api/group_stocks?group=Biotechnology&kind=sector")
        self.assertEqual(sec_drill_resp.status_code, 200)
        sec_drill = sec_drill_resp.get_json()
        self.assertEqual(sec_drill["group"], "Biotechnology")
        self.assertEqual(sec_drill["kind"], "sector")
        self.assertGreater(sec_drill["count"], 0)
        self.assertIn("stocks", sec_drill)
        st0 = sec_drill["stocks"][0]
        self.assertIn("symbol", st0)
        self.assertIn("price", st0)
        self.assertIn("d1", st0)
        self.assertIn("w1", st0)
        self.assertIn("m1", st0)
        self.assertIn("m3", st0)

        thm_drill_resp = self.client.get("/api/group_stocks?group=Photonics&kind=theme")
        self.assertEqual(thm_drill_resp.status_code, 200)
        thm_drill = thm_drill_resp.get_json()
        self.assertEqual(thm_drill["group"], "Photonics")
        self.assertEqual(thm_drill["kind"], "theme")
        self.assertGreater(thm_drill["count"], 0)
        self.assertIn("stocks", thm_drill)

        # Missing group parameter returns 400
        bad_resp = self.client.get("/api/group_stocks")
        self.assertEqual(bad_resp.status_code, 400)

    def test_adr_pct_and_ext_sma50_adr_fields(self):
        # 1. /api/catalog has adr_pct and ext_sma50_adr for stocks and etfs
        resp = self.client.get("/api/catalog?limit=50")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        stocks = data.get("stocks", [])
        self.assertTrue(len(stocks) > 0)
        s0 = stocks[0]
        self.assertIn("adr_pct", s0)
        self.assertIn("ext_sma50_adr", s0)

        etfs = data.get("etfs", [])
        self.assertTrue(len(etfs) > 0)
        e0 = etfs[0]
        self.assertIn("adr_pct", e0)
        self.assertIn("ext_sma50_adr", e0)

        # 2. /api/group_stocks returns adr_pct and ext_sma50_adr for constituent stocks
        grp_resp = self.client.get("/api/group_stocks?group=Photonics&kind=theme")
        self.assertEqual(grp_resp.status_code, 200)
        grp_data = grp_resp.get_json()
        self.assertGreater(grp_data["count"], 0)
        stk = grp_data["stocks"][0]
        self.assertIn("adr_pct", stk)
        self.assertIn("ext_sma50_adr", stk)

        # 3. /api/chart returns adr_pct and ext_sma50_adr in performance dict
        chart_resp = self.client.get("/api/chart?symbol=SPY&history=1y")
        self.assertEqual(chart_resp.status_code, 200)
        cdata = chart_resp.get_json()
        perf = cdata.get("performance", {})
        self.assertIn("adr_pct", perf)
        self.assertIn("ext_sma50_adr", perf)

    def test_sync_tier1_ep_watchlist(self):
        # 1. Sync Tier 1 watchlist directly
        res = serve_watchlist.sync_tier1_ep_watchlist(max_items=15)
        self.assertEqual(res["status"], "ok")
        self.assertGreaterEqual(res["total_items"], 5)
        self.assertIn("XP", res["symbols"])
        self.assertIn("KOD", res["symbols"])
        self.assertTrue(bool(res.get("latest_ep_symbol")))
        self.assertTrue(bool(res.get("latest_ep_date")))

        # 2. Verify via /api/watchlists that the updated watchlist is returned
        wl_resp = self.client.get("/api/watchlists")
        self.assertEqual(wl_resp.status_code, 200)
        wl_data = wl_resp.get_json()
        t1_group = next((g for g in wl_data["groups"] if g["id"] == "wl_tier1"), None)
        self.assertIsNotNone(t1_group)
        self.assertGreaterEqual(len(t1_group["items"]), 5)
        self.assertEqual(t1_group["items"][0]["id"], res["latest_ep_symbol"])
        self.assertEqual(t1_group["items"][0]["id"], res["symbols"][0])

        # 3. Verify /api/reload_dataset triggers sync
        rel_resp = self.client.post("/api/reload_dataset")
        self.assertEqual(rel_resp.status_code, 200)
        rel_data = rel_resp.get_json()
        self.assertIn("tier1_watchlist", rel_data)
        self.assertEqual(rel_data["tier1_watchlist"]["status"], "ok")

    def test_futures_wickless_pivot_logging_and_api(self):
        """Verifies that real-time wickless pivot detections are documented to CSV & log files
        with exact local & ET timestamps, exact price level, deduplication, and queryable via API,
        without polluting production files."""
        from pathlib import Path
        test_csv_p = serve_watchlist.DATA_DIR / "test_futures_wickless_pivot_detections.csv"
        test_log_p = serve_watchlist.LOGS_DIR / "test_futures_wickless_pivots.log"
        try:
            unique_test_ts = f"2026-10-23 18:{int(time.time()) % 60:02d}:00"
            test_price = 21456.75
            test_record = {
                "symbol": "NQ=F",
                "interval": "15m",
                "pivot_type": "WL High",
                "direction": "SHORT",
                "exact_detection_level": test_price,
                "touch_time_et": "18:05:22 ET",
                "bar_time": unique_test_ts,
                "prob_pct": 76.5,
                "threshold_pct": 50.0,
                "current_price": 21450.0,
                "mfe_pts": 54.0,
                "mae_pts": 14.5,
                "source": "UnitTest Intraday Detection",
            }

            # 1. Direct logging call
            res1 = serve_watchlist.log_futures_wickless_detection(test_record)
            self.assertEqual(res1["status"], "ok")
            self.assertEqual(res1["symbol"], "NQ=F")
            self.assertEqual(res1["exact_detection_level"], test_price)
            self.assertTrue(bool(res1["detection_time_local"]))
            self.assertIn("ET", res1["detection_time_et"])
            self.assertTrue(Path(res1["file_csv"]).exists())
            self.assertTrue(Path(res1["file_log"]).exists())
            self.assertIn("test_futures_wickless_pivot_detections", res1["file_csv"])

            # 2. Duplicate detection is safely debounced
            res2 = serve_watchlist.log_futures_wickless_detection(test_record)
            self.assertEqual(res2["status"], "already_logged")

            # 3. Test API POST endpoint with a different detection
            unique_test_ts2 = f"2026-10-23 19:{int(time.time()) % 60:02d}:00"
            test_price2 = 21320.50
            api_post_record = {
                "symbol": "MNQ=F",
                "interval": "5m",
                "pivot_type": "WL Low",
                "direction": "LONG",
                "exact_detection_level": test_price2,
                "touch_time_et": "19:12:08 ET",
                "bar_time": unique_test_ts2,
                "prob_pct": 69.2,
                "threshold_pct": 50.0,
                "current_price": 21325.25,
                "mfe_pts": 42.0,
                "mae_pts": 10.0,
                "source": "UnitTest API Detection",
            }
            post_resp = self.client.post(
                "/api/record_futures_wickless_detection",
                json=api_post_record,
            )
            self.assertEqual(post_resp.status_code, 200)
            post_data = post_resp.get_json()
            self.assertEqual(post_data["status"], "ok")
            self.assertEqual(post_data["symbol"], "MNQ=F")
            self.assertEqual(post_data["exact_detection_level"], test_price2)

            # 4. Test API GET endpoint to retrieve documented detections
            get_resp = self.client.get("/api/futures_wickless_detections?limit=50")
            self.assertEqual(get_resp.status_code, 200)
            get_data = get_resp.get_json()
            self.assertEqual(get_data["status"], "ok")
            self.assertGreaterEqual(get_data["total_count"], 2)
            detections = get_data["detections"]
            self.assertTrue(any(d.get("symbol") == "MNQ=F" and float(d.get("exact_detection_level", 0)) == test_price2 for d in detections))

            # Verify production file was NOT polluted
            if serve_watchlist.FUTURES_WICKLESS_LOG_CSV.exists():
                prod_content = serve_watchlist.FUTURES_WICKLESS_LOG_CSV.read_text(encoding="utf-8")
                self.assertNotIn("UnitTest Intraday Detection", prod_content)
                self.assertNotIn("UnitTest API Detection", prod_content)
        finally:
            if test_csv_p.exists():
                test_csv_p.unlink(missing_ok=True)
            if test_log_p.exists():
                test_log_p.unlink(missing_ok=True)

    def test_is_futures_market_open_schedule(self):
        """Verifies CME Globex market open/closed schedule."""
        from zoneinfo import ZoneInfo
        import datetime as dt
        import nq_ml_engine

        tz = ZoneInfo("America/New_York")
        # Friday 16:30 ET -> Open
        t_fri_open = dt.datetime(2026, 10, 23, 16, 30, tzinfo=tz)
        is_open, _ = nq_ml_engine.is_futures_market_open(t_fri_open)
        self.assertTrue(is_open)

        # Friday 17:05 ET -> Closed (weekend)
        t_fri_close = dt.datetime(2026, 10, 23, 17, 5, tzinfo=tz)
        is_open, reason = nq_ml_engine.is_futures_market_open(t_fri_close)
        self.assertFalse(is_open)
        self.assertIn("weekend", reason.lower())

        # Saturday 12:00 ET -> Closed (weekend)
        t_sat = dt.datetime(2026, 10, 24, 12, 0, tzinfo=tz)
        is_open, _ = nq_ml_engine.is_futures_market_open(t_sat)
        self.assertFalse(is_open)

        # Sunday 17:30 ET -> Closed (weekend before 18:00)
        t_sun_early = dt.datetime(2026, 10, 25, 17, 30, tzinfo=tz)
        is_open, _ = nq_ml_engine.is_futures_market_open(t_sun_early)
        self.assertFalse(is_open)

        # Sunday 18:05 ET -> Open (Globex start)
        t_sun_open = dt.datetime(2026, 10, 25, 18, 5, tzinfo=tz)
        is_open, _ = nq_ml_engine.is_futures_market_open(t_sun_open)
        self.assertTrue(is_open)

        # Wednesday 17:30 ET -> Daily maintenance pause
        t_wed_pause = dt.datetime(2026, 10, 21, 17, 30, tzinfo=tz)
        is_open, reason = nq_ml_engine.is_futures_market_open(t_wed_pause)
        self.assertFalse(is_open)
        self.assertIn("maintenance", reason.lower())

        # Wednesday 18:30 ET -> Open
        t_wed_open = dt.datetime(2026, 10, 21, 18, 30, tzinfo=tz)
        is_open, _ = nq_ml_engine.is_futures_market_open(t_wed_open)
        self.assertTrue(is_open)

        # Micro Bitcoin (MBT) & Bitcoin (BTC):
        # Saturday 02:00 ET: MBT is OPEN (overnight trading after Friday session)
        t_sat_night = dt.datetime(2026, 10, 24, 2, 0, tzinfo=tz)
        is_open_mbt_night, _ = nq_ml_engine.is_futures_market_open("MBT", t_sat_night)
        self.assertTrue(is_open_mbt_night)

        # Saturday 04:00 ET: MBT is CLOSED during CME weekly system maintenance (03:00 to 05:00 ET)
        t_sat_maint = dt.datetime(2026, 10, 24, 4, 0, tzinfo=tz)
        is_open_mbt_maint, reason_mbt = nq_ml_engine.is_futures_market_open("MBT", t_sat_maint)
        self.assertFalse(is_open_mbt_maint)
        self.assertIn("maintenance", reason_mbt.lower())

        # Saturday 10:15 ET: MBT & BTC are CLOSED for weekend (after 05:00 ET)
        is_open_mbt, reason_mbt_sat = nq_ml_engine.is_futures_market_open("MBT", t_sat)
        self.assertFalse(is_open_mbt)
        self.assertIn("weekend", reason_mbt_sat.lower())
        is_open_btc, reason_btc_sat = nq_ml_engine.is_futures_market_open("BTC=F", t_sat)
        self.assertFalse(is_open_btc)
        self.assertIn("weekend", reason_btc_sat.lower())

        # Sunday 10:00 ET: MBT & NQ are BOTH CLOSED for weekend (before 18:00 ET)
        t_sun_morn = dt.datetime(2026, 10, 25, 10, 0, tzinfo=tz)
        self.assertFalse(nq_ml_engine.is_futures_market_open("MBT", t_sun_morn)[0])
        self.assertFalse(nq_ml_engine.is_futures_market_open("NQ=F", t_sun_morn)[0])

        # Sunday 18:30 ET: MBT & NQ are BOTH OPEN for new week
        self.assertTrue(nq_ml_engine.is_futures_market_open("MBT", t_sun_open)[0])
        self.assertTrue(nq_ml_engine.is_futures_market_open("NQ=F", t_sun_open)[0])

        # Holidays:
        # Thanksgiving Day 2026 (2026-11-26):
        # 1. Morning (10:00 ET): Traditional futures open
        t_tg_morn = dt.datetime(2026, 11, 26, 10, 0, tzinfo=tz)
        self.assertTrue(nq_ml_engine.is_futures_market_open("NQ=F", t_tg_morn)[0])
        # 2. Afternoon (14:00 ET): Traditional futures halted between 13:00 and 18:00 ET
        t_tg_halt = dt.datetime(2026, 11, 26, 14, 0, tzinfo=tz)
        is_open_tg, reason_tg = nq_ml_engine.is_futures_market_open("NQ=F", t_tg_halt)
        self.assertFalse(is_open_tg)
        self.assertIn("halted for thanksgiving", reason_tg.lower())
        # But MBT remains OPEN on Thanksgiving afternoon
        self.assertTrue(nq_ml_engine.is_futures_market_open("MBT", t_tg_halt)[0])
        # 3. Evening (19:00 ET): Traditional futures reopen for Friday session
        t_tg_eve = dt.datetime(2026, 11, 26, 19, 0, tzinfo=tz)
        self.assertTrue(nq_ml_engine.is_futures_market_open("NQ=F", t_tg_eve)[0])

        # Christmas Day:
        # Wednesday Christmas 2024 (2024-12-25) at noon: Closed
        t_xmas_noon = dt.datetime(2024, 12, 25, 12, 0, tzinfo=tz)
        is_open_xmas, reason_xmas = nq_ml_engine.is_futures_market_open("GC=F", t_xmas_noon)
        self.assertFalse(is_open_xmas)
        self.assertIn("christmas", reason_xmas.lower())
        # Wednesday Christmas evening (19:00 ET): Reopens for Thursday session
        t_xmas_eve = dt.datetime(2024, 12, 25, 19, 0, tzinfo=tz)
        self.assertTrue(nq_ml_engine.is_futures_market_open("GC=F", t_xmas_eve)[0])

        # Black Friday early close (2026-11-27 at 14:00 ET): Closed after 13:15 ET
        t_bf = dt.datetime(2026, 11, 27, 14, 0, tzinfo=tz)
        is_open_bf, reason_bf = nq_ml_engine.is_futures_market_open("NQ=F", t_bf)
        self.assertFalse(is_open_bf)
        self.assertIn("black friday", reason_bf.lower())

    def test_gc_clean_intraday_prices_no_settlement_spike(self):
        """Verifies GC 15m chart does not contain artificial 4060.40 settlement spike."""
        resp = self.client.get("/api/chart?symbol=GC=F&interval=15m&model_ver=wickless")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("bars", data)
        bars = data["bars"]
        self.assertGreater(len(bars), 10)
        # Verify no bar has a high anywhere near 4060.40 (actual Friday close was ~4010)
        for b in bars[-10:]:
            self.assertLess(float(b.get("high", 0)), 4040.0, f"Spike detected in bar {b}")

    def test_historical_bars_never_generate_realtime_alerts_or_detections(self):
        """Verifies that historical bars with active trade plans NEVER generate real-time alerts or detections."""
        # 1. Direct evaluate_nq_realtime_multi_tf test on BTC=F 4H
        res = nq_ml_engine.evaluate_nq_realtime_multi_tf(
            live_bar=None, threshold_pct=45.0, horizon_k=8, symbol="BTC=F", use_wickless=True, enforce_market_hours=False
        )
        alerts = res.get("alerts", [])
        # The 2026-10-23 20:00 bar had 66.5% probability, but it is historical, NOT the current bar.
        for a in alerts:
            self.assertTrue(a.get("is_live_bar_triggered", False))
            self.assertTrue(a.get("is_current_bar", False))
            self.assertNotEqual(a.get("bar_time"), "2026-10-23 20:00", "Historical bar leaked into real-time alerts!")

        # 2. Market hours test for BTC=F on Saturday
        tz = ZoneInfo("America/New_York")
        t_sat_now = dt.datetime(2026, 10, 24, 10, 15, 23, tzinfo=tz)
        mkt_open, status = nq_ml_engine.is_futures_market_open("BTC=F", now_et=t_sat_now)
        self.assertFalse(mkt_open)
        self.assertIn("weekend", status.lower())

    def test_chart_history_windows_5y_10y_and_full(self):
        """Verifies 5Y, 10Y, MAX, and FULL history windows in /api/chart and HTML buttons."""
        # 1. 5Y returns 1260 bars
        r_5y = self.client.get("/api/chart?symbol=AMZN&history=5y")
        self.assertEqual(r_5y.status_code, 200)
        bars_5y = r_5y.get_json()["bars"]
        self.assertEqual(len(bars_5y), 1260)

        # 2. 10Y returns 2520 bars
        r_10y = self.client.get("/api/chart?symbol=AMZN&history=10y")
        self.assertEqual(r_10y.status_code, 200)
        bars_10y = r_10y.get_json()["bars"]
        self.assertEqual(len(bars_10y), 2520)

        # 3. MAX and FULL return all available bars (> 2500)
        r_max = self.client.get("/api/chart?symbol=AMZN&history=max")
        self.assertEqual(r_max.status_code, 200)
        bars_max = r_max.get_json()["bars"]
        self.assertGreaterEqual(len(bars_max), 2520)

        r_full = self.client.get("/api/chart?symbol=AMZN&history=full")
        self.assertEqual(r_full.status_code, 200)
        bars_full = r_full.get_json()["bars"]
        self.assertEqual(len(bars_full), len(bars_max))

        # 4. Verify HTML toolbar contains 5Y, 10Y, and MAX buttons, and CSS does not hide them
        r_html = self.client.get("/")
        self.assertEqual(r_html.status_code, 200)
        html = r_html.get_data(as_text=True)
        self.assertIn('id="tf_5y"', html)
        self.assertIn('id="tf_10y"', html)
        self.assertIn('id="tf_full"', html)
        self.assertNotIn('#tf_5y, #tf_full { display: none', html)

    def test_sector_drilldown_constituent_stocks_and_member_count(self):
        """Regression test: verifies that all 123 sub-sectors (such as Insurance - Property & Casualty)
        properly map constituent stocks, return positive member counts in /api/catalog, return
        enriched stocks with multi-timeframe returns in /api/group_stocks, and generate composite bars."""
        import labels
        labels.load()

        # 1. Labels mapping check
        ipc_syms = labels.tickers_in_sector("Insurance - Property & Casualty")
        self.assertGreaterEqual(len(ipc_syms), 30)
        self.assertIn("ALL", ipc_syms)
        self.assertIn("PGR", ipc_syms)

        # 2. /api/catalog member_count check (filtered to active institutional universe)
        r_cat = self.client.get("/api/catalog")
        self.assertEqual(r_cat.status_code, 200)
        cat_data = r_cat.get_json()
        ipc_sec = next((s for s in cat_data.get("sectors", []) if s.get("name") == "Insurance - Property & Casualty"), None)
        self.assertIsNotNone(ipc_sec)
        self.assertGreaterEqual(ipc_sec.get("member_count", 0), 10)

        # 3. /api/group_stocks constituent drilldown check
        r_stocks = self.client.get("/api/group_stocks?group=Insurance%20-%20Property%20%26%20Casualty&kind=sector")
        self.assertEqual(r_stocks.status_code, 200)
        stocks_data = r_stocks.get_json()
        self.assertGreaterEqual(stocks_data.get("count", 0), 10)
        self.assertGreaterEqual(len(stocks_data.get("stocks", [])), 10)
        first_stk = stocks_data["stocks"][0]
        self.assertIn("symbol", first_stk)
        self.assertIn("price", first_stk)
        self.assertIn("adr_pct", first_stk)
        self.assertIn("w1", first_stk)

        # 4. Composite index chart check
        r_chart = self.client.get("/api/chart?symbol=SECTOR:Insurance%20-%20Property%20%26%20Casualty")
        self.assertEqual(r_chart.status_code, 200)
        chart_data = r_chart.get_json()
        self.assertGreater(len(chart_data.get("bars", [])), 100)
        self.assertEqual(chart_data.get("asset", {}).get("type"), "sector")

    def test_trendlab_pivot_model_integration_daily(self):
        """Verifies Port 8789 /api/chart serves TrendLab Pine Swings ML causal pivot detections on daily bars."""
        resp = self.client.get("/api/chart?symbol=SPY&model_ver=trendlab")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("exhaustion", data)
        exh = data["exhaustion"]
        self.assertEqual(exh.get("model_ver"), "trendlab")
        self.assertIn("ut_high_events", exh)
        self.assertIn("ut_low_events", exh)
        self.assertGreater(len(exh["ut_high_events"]), 0)
        self.assertGreater(len(exh["ut_low_events"]), 0)
        first_ev = exh["ut_high_events"][0]
        self.assertIn("date", first_ev)
        self.assertIn("prob_pct", first_ev)
        self.assertIn("high", first_ev)
        self.assertIn("close", first_ev)

    def test_trendlab_pivot_model_integration_futures_intraday(self):
        """Verifies Port 8789 /api/chart serves TrendLab Pine Swings ML causal pivot detections on futures intraday bars."""
        resp = self.client.get("/api/chart?symbol=NQ=F&interval=15m&model_ver=trendlab")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("exhaustion", data)
        exh = data["exhaustion"]
        self.assertEqual(exh.get("model_ver"), "trendlab")
        self.assertIn("ut_high_events", exh)
        self.assertIn("ut_low_events", exh)
        self.assertGreater(len(exh["ut_high_events"]), 0)
        self.assertGreater(len(exh["ut_low_events"]), 0)

    def test_etf_constituent_stocks_and_chart_zoom_retention(self):
        """Regression test: verifies that SPDR & sector/industry ETFs map constituent stocks,
        /api/catalog reports member counts for ETFs, /api/group_stocks serves ETF constituents,
        and HTML/JS preserves chart X-axis zoom level across ticker selections."""
        import serve_watchlist

        # 1. Helper function resolves constituents for SPDR sectors & industry ETFs
        xlk_members = serve_watchlist.get_etf_constituent_symbols("XLK")
        self.assertGreaterEqual(len(xlk_members), 200)
        self.assertIn("MSFT", xlk_members)
        self.assertIn("NVDA", xlk_members)

        xbi_members = serve_watchlist.get_etf_constituent_symbols("XBI")
        self.assertGreaterEqual(len(xbi_members), 100)

        smh_members = serve_watchlist.get_etf_constituent_symbols("SMH")
        self.assertGreaterEqual(len(smh_members), 40)
        self.assertIn("NVDA", smh_members)

        # 2. /api/catalog includes member_count for ETF items
        resp_cat = self.client.get("/api/catalog")
        self.assertEqual(resp_cat.status_code, 200)
        cat_data = resp_cat.get_json()
        etfs = cat_data.get("etfs", [])
        xlk_item = next((e for e in etfs if e.get("symbol") == "XLK"), None)
        self.assertIsNotNone(xlk_item)
        self.assertEqual(xlk_item.get("member_count"), len(xlk_members))
        self.assertEqual(xlk_item.get("focus"), "Technology")

        # 3. /api/group_stocks with kind=etf returns full stock dataset
        resp_gs = self.client.get("/api/group_stocks?group=XLK&kind=etf")
        self.assertEqual(resp_gs.status_code, 200)
        gs_data = resp_gs.get_json()
        self.assertEqual(gs_data.get("count"), len(xlk_members))
        self.assertGreaterEqual(len(gs_data.get("stocks", [])), 200)
        stk0 = gs_data["stocks"][0]
        self.assertIn("symbol", stk0)
        self.assertIn("price", stk0)

        # 4. HTML/JS includes ETF sector badge, group stocks opener, and X-axis zoom preservation
        resp_html = self.client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        html = resp_html.get_data(as_text=True)
        self.assertIn("etf-sector-badge", html)
        self.assertIn("openExplorerGroupStocks('${it.symbol}', 'etf')", html)
        self.assertIn("const span = savedLogicalRange.to - savedLogicalRange.from", html)
        self.assertIn("const offsetFromRight = (prevBarsLen - 1) - savedLogicalRange.to", html)
        self.assertIn("const newTo = (newBarsLen - 1) - offsetFromRight", html)
        self.assertIn("chart.timeScale().setVisibleLogicalRange({ from: newFrom, to: newTo })", html)

    def test_filtered_active_universe_enforcement(self):
        """Verifies that Port 8789 enforces the institutional filtered active universe
        (ADR >= 2.0%, $Vol >= $20M, Price >= $5, 50d Vol >= 750k/100k) across catalog,
        ETF constituents, sector/theme members, and constituent drilldowns."""
        import universe as uni
        import serve_watchlist
        import thematic_engine

        active = uni.active_symbols()
        self.assertIsNotNone(active)
        self.assertGreater(len(active), 1000)

        # 1. Catalog stock count reflects filtered universe (~1,681), NOT 6,240
        resp_cat = self.client.get("/api/catalog?limit=500")
        self.assertEqual(resp_cat.status_code, 200)
        cat_data = resp_cat.get_json()
        counts = cat_data.get("counts", {})
        self.assertLessEqual(counts.get("stocks", 0), 2500)
        self.assertGreaterEqual(counts.get("stocks", 0), 1200)

        # Every stock returned in catalog belongs to the active filtered universe
        for s in cat_data.get("stocks", []):
            self.assertIn(s["symbol"], active)

        # 2. ETF constituents strictly belong to active universe
        xlk_stocks = serve_watchlist.get_etf_constituent_symbols("XLK")
        for sym in xlk_stocks:
            self.assertIn(sym, active)

        # 3. Sector constituent drilldown strictly belongs to active universe
        eng = thematic_engine.get_thematic_engine()
        tech_data = eng.get_group_stocks("Technology", "sector")
        for stk in tech_data.get("stocks", []):
            self.assertIn(stk["symbol"], active)

        # 4. HTML displays dynamic active count instead of hardcoded 6.2k
        resp_html = self.client.get("/")
        html = resp_html.get_data(as_text=True)
        self.assertNotIn("Stocks (6.2k)", html)
        self.assertIn('id="stock_tab_count"', html)

    def test_dc_volatility_contractions_and_8789_filter(self):
        """Verifies DC Volatility Contractions translation (DCLadderKernelV7) and Port 8789 app filter."""
        import dc_contractions
        import datastore
        import numpy as np

        # 1. Test DC Kernel & Volatility Contraction calculations on AMZN
        df_amzn = datastore.load_bars("AMZN")
        self.assertIsNotNone(df_amzn)
        self.assertGreater(len(df_amzn), 100)

        atr = dc_contractions.compute_atr(df_amzn, 14)
        self.assertEqual(len(atr), len(df_amzn))
        self.assertFalse(np.isnan(atr[-1]))
        self.assertGreater(atr[-1], 0)

        pivots, atr_arr, dev_state = dc_contractions.compute_dc_pivots(df_amzn.tail(300), theta_mult=1.20)
        self.assertGreaterEqual(len(pivots), 4)
        for i in range(1, len(pivots)):
            self.assertNotEqual(pivots[i].is_high, pivots[i - 1].is_high, "Pivots must strictly alternate high and low")

        patterns = dc_contractions.evaluate_contractions(df_amzn.tail(300), pivots, atr_arr, max_age_bars=50)
        self.assertIsInstance(patterns, list)

        # 2. Test scan_stock_contraction
        res_stock = dc_contractions.scan_stock_contraction(df_amzn)
        if res_stock:
            self.assertTrue(res_stock["is_contracting"])
            self.assertIn("type_name", res_stock)
            self.assertIn("box", res_stock)
            self.assertIn("top", res_stock["box"])
            self.assertIn("bottom", res_stock["box"])

        # 3. Test /api/contractions endpoint
        r_contr = self.client.get("/api/contractions")
        self.assertEqual(r_contr.status_code, 200)
        d_contr = r_contr.get_json()
        self.assertEqual(d_contr["status"], "ok")
        self.assertGreater(d_contr["count"], 50)
        self.assertIn("stocks", d_contr)
        self.assertGreater(len(d_contr["stocks"]), 50)
        s0 = d_contr["stocks"][0]
        self.assertIn("contraction", s0)
        self.assertTrue(s0["contraction"]["is_contracting"])

        # 4. Test /api/catalog?type=stock&contracting=1 filter
        r_cat = self.client.get("/api/catalog?type=stock&contracting=1&limit=50")
        self.assertEqual(r_cat.status_code, 200)
        d_cat = r_cat.get_json()
        for stk in d_cat.get("stocks", []):
            self.assertIn("contraction", stk)
            self.assertIsNotNone(stk["contraction"])
            self.assertTrue(stk["contraction"]["is_contracting"])

        # 5. Test /api/chart contains contractions payload
        r_chart = self.client.get("/api/chart?symbol=AMZN&history=1y")
        self.assertEqual(r_chart.status_code, 200)
        d_chart = r_chart.get_json()
        self.assertIn("contractions", d_chart)

        # 6. Test HTML contains contraction UI elements
        resp_html = self.client.get("/")
        html = resp_html.get_data(as_text=True)
        self.assertIn('id="stock_perf_controls"', html)
        self.assertIn('id="btn_stock_contracting"', html)
        self.assertIn('id="hdr_contraction_badge"', html)
        self.assertIn('id="dc_contraction_card"', html)

        # 7. Verify broken-out stock (COAG as of 2026-11-16 breakout window) is excluded from active coiling
        df_coag = datastore.load_bars("COAG")
        if df_coag is not None:
            res_coag = dc_contractions.scan_stock_contraction(df_coag.loc[:"2026-11-16"])
            self.assertIsNone(res_coag, "COAG broke out above its coil box and must not be marked as actively coiling")

    def test_stock_sorting_options_1d_3w_and_since_date(self):
        # 1. Verify HTML toolbar has 1D %, 3W %, Since date chip and date input
        resp_html = self.client.get("/")
        self.assertEqual(resp_html.status_code, 200)
        html = resp_html.get_data(as_text=True)
        self.assertIn('id="sort_stk_ret_1d"', html)
        self.assertIn('id="sort_stk_ret_3w"', html)
        self.assertIn('id="sort_stk_since_date"', html)
        self.assertIn('id="input_stk_since_date"', html)
        self.assertIn('id="pf_3w"', html)
        self.assertIn("fetchSinceDateReturns", html)
        self.assertIn("onSinceDateChanged", html)

        # 2. Verify /api/returns_since validation and calculation
        r_err = self.client.get("/api/returns_since")
        self.assertEqual(r_err.status_code, 400)

        r_ok = self.client.get("/api/returns_since?date=2026-10-01")
        self.assertEqual(r_ok.status_code, 200)
        d_since = r_ok.get_json()
        self.assertEqual(d_since.get("status"), "ok")
        self.assertIn("baseline_date", d_since)
        self.assertIn("latest_date", d_since)
        self.assertIn("returns", d_since)
        self.assertGreater(len(d_since["returns"]), 100)

        # 3. Verify /api/catalog includes ret_3w and ret_1d on stocks and ETFs
        r_cat = self.client.get("/api/catalog?limit=50")
        self.assertEqual(r_cat.status_code, 200)
        d_cat = r_cat.get_json()
        self.assertTrue(len(d_cat.get("stocks", [])) > 0)
        stk0 = d_cat["stocks"][0]
        self.assertIn("ret_1d", stk0)
        self.assertIn("ret_3w", stk0)

        if d_cat.get("etfs"):
            etf0 = d_cat["etfs"][0]
            self.assertIn("ret_1d", etf0)
            self.assertIn("ret_3w", etf0)


if __name__ == "__main__":
    unittest.main()




