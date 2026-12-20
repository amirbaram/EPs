#!/usr/bin/env python3
"""tests/test_themes_exporter.py — Regression tests for standardized 2-layer taxonomy (labels.py)
and Peer Behavior & TradingView Watchlist Exporter (serve_themes.py, Port 8794)."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import labels
import serve_themes


class TestThemesTaxonomyAndExporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        labels.reload()
        serve_themes.app.config["TESTING"] = True
        cls.client = serve_themes.app.test_client()

    def test_standardized_two_layer_taxonomy_and_no_hallucinations(self):
        """Verifies granular 1-to-1 industries, clean curated themes, zero ETFs, and zero hallucinations."""
        # Layer 1: Granular Yahoo Finance Industries
        self.assertEqual(labels.sector("MU"), "Semiconductors")
        self.assertEqual(labels.sector("NVDA"), "Semiconductors")
        self.assertEqual(labels.sector("COIN"), "Financial Data & Stock Exchanges")
        self.assertEqual(labels.sector("CRWD"), "Software - Infrastructure")
        self.assertEqual(labels.sector("RKLB"), "Aerospace & Defense")

        # Layer 2: Curated themes deduplicated & stripped of generic filler tags
        all_th = set(labels.all_themes())
        self.assertGreaterEqual(len(all_th), 50)
        self.assertIn("Artificial Intelligence", all_th)
        self.assertIn("Biotech", all_th)
        self.assertNotIn("Biotechnology", all_th)
        self.assertIn("Uranium & Nuclear", all_th)
        self.assertNotIn("Uranium", all_th)
        self.assertIn("Space & Satellites", all_th)
        self.assertNotIn("Growth Stocks", all_th)
        self.assertNotIn("Disruptive Innovation", all_th)

        # Zero ETFs or money-market artifacts inside stock themes
        for bad_sym in ("PPH", "PBE", "IBB", "SMH", "CIBR", "FGXXX"):
            self.assertEqual(labels.themes(bad_sym), [], f"{bad_sym} should not be in stock themes")

        # Zero hallucinations from noisy ticker_group_membership.csv
        self.assertNotIn("AGM", labels.tickers_in_theme("Data Centers"))
        self.assertNotIn("AGM", labels.tickers_in_theme("Solar"))
        self.assertNotIn("BATRK", labels.tickers_in_theme("Lithium & Batteries"))
        self.assertNotIn("AAON", labels.tickers_in_theme("Pharma"))
        self.assertNotIn("ALG", labels.tickers_in_theme("Artificial Intelligence"))
        self.assertNotIn("AMRX", labels.tickers_in_theme("Aerospace & Defense"))

        # Deterministic industry -> parent theme rollup fixes Top-10-ETF-holdings omissions
        retail_syms = labels.tickers_in_theme("Retail")
        for sym in ("KSS", "ANF", "CROX", "DLTR", "TGT", "WMT", "LULU"):
            self.assertIn(sym, retail_syms, f"{sym} should roll up into Retail theme")
        self.assertIn("AMAT", labels.tickers_in_theme("Semiconductors"))
        self.assertIn("ASML", labels.tickers_in_theme("Semiconductors"))
        self.assertIn("KTOS", labels.tickers_in_theme("Aerospace & Defense"))
        self.assertIn("KGC", labels.tickers_in_theme("Gold & Gold Miners"))
        self.assertIn("ZIM", labels.tickers_in_theme("Marine Shipping"))

        # Curated leader memberships & alias resolution
        self.assertEqual(labels.tickers_in_theme("Biotechnology"), labels.tickers_in_theme("Biotech"))
        self.assertIn("COIN", labels.tickers_in_theme("Crypto & Blockchain"))
        self.assertIn("VRT", labels.tickers_in_theme("Data Centers"))
        self.assertIn("DLR", labels.tickers_in_theme("Data Centers"))
        self.assertIn("WDC", labels.tickers_in_theme("Memory"))
        self.assertIn("RKLB", labels.tickers_in_theme("Space & Satellites"))
        self.assertIn("VST", labels.tickers_in_theme("Uranium & Nuclear"))
        self.assertIn("IONQ", labels.tickers_in_theme("Quantum Computing"))

    def test_serve_themes_endpoints_peer_health_and_strict_json(self):
        """Verifies /, /api/groups, /api/leaders, /api/lookup peer health cards, proxy ETF inclusion,
        strict peers, and NaN-free JSON export."""
        r_home = self.client.get("/")
        self.assertEqual(r_home.status_code, 200)
        html = r_home.get_data(as_text=True)
        self.assertIn("Themes, Sectors &amp; Leaders", html)
        # Export preview textarea removed; 50/50 split + 8786-style chart + keyboard nav present
        self.assertNotIn("export-box", html)
        self.assertIn("top-list-pane", html)
        self.assertIn("bottom-chart-pane", html)
        self.assertIn("CHART_MIN_RIGHT_OFFSET", html)
        self.assertIn("getVisibleLogicalRange", html)
        self.assertIn("setVisibleLogicalRange", html)
        self.assertIn("ArrowDown", html)
        self.assertIn("ArrowUp", html)
        for el_id in ("ls-coil-tier", "ls-min-coil", "ls-min-accum", "ch-ov-sqz", "ch-ov-ols", "sortPeers('contraction_score')", "sortPeers('accum_score')", 'value="coil_accum"'):
            self.assertIn(el_id, html)
        self.assertNotIn('id="ch-ov-sqz" onchange="toggleChartOverlays()" checked', html)
        self.assertNotIn('id="ch-ov-ols" onchange="toggleChartOverlays()" checked', html)

        # /api/leading_stocks with default filters (>100M, >3% ADR, RS 80+) and Trend Postures
        r_ls = self.client.get("/api/leading_stocks?min_rs=80&min_dvol_m=100&min_adr_pct=3.0&trend=all")
        self.assertEqual(r_ls.status_code, 200)
        ls_d = r_ls.get_json()
        self.assertGreater(ls_d["count"], 5)
        for row in ls_d["rows"][:20]:
            self.assertGreaterEqual(row["rs_score"], 80)
            self.assertGreaterEqual(row["dollar_vol_m"], 100.0)
            self.assertGreaterEqual(row["adr_pct"], 3.0)
        self.assertNotIn("###", ls_d["copy_text"])

        # Contraction & accumulation filters + sorting on /api/leading_stocks
        r_ls_coil = self.client.get("/api/leading_stocks?min_rs=70&min_dvol_m=50&min_adr_pct=2.0&min_coil=50&sort_by=contraction_score")
        self.assertEqual(r_ls_coil.status_code, 200)
        coil_rows = r_ls_coil.get_json()["rows"]
        self.assertGreater(len(coil_rows), 0)
        c_scores = [r["contraction_score"] for r in coil_rows[:25] if r.get("contraction_score") is not None]
        self.assertEqual(c_scores, sorted(c_scores, reverse=True))
        self.assertTrue(all(sc >= 50.0 for sc in c_scores))

        r_ls_acc = self.client.get("/api/leading_stocks?min_rs=70&min_dvol_m=50&min_adr_pct=2.0&min_accum=60&sort_by=accum_score")
        self.assertEqual(r_ls_acc.status_code, 200)
        acc_rows = r_ls_acc.get_json()["rows"]
        self.assertGreater(len(acc_rows), 0)
        a_scores = [r["accum_score"] for r in acc_rows[:25] if r.get("accum_score") is not None]
        self.assertEqual(a_scores, sorted(a_scores, reverse=True))
        self.assertTrue(all(sc >= 60.0 for sc in a_scores))

        r_ls_stg2 = self.client.get("/api/leading_stocks?min_rs=70&min_dvol_m=100&min_adr_pct=3.0&trend=stage2")
        self.assertEqual(r_ls_stg2.status_code, 200)
        for row in r_ls_stg2.get_json()["rows"][:10]:
            self.assertTrue(row["stage2"])

        # /api/chart/<symbol> returns 8786-style MAs + RS vs SPY line + contraction & overlays
        r_ch = self.client.get("/api/chart/NVDA")
        self.assertEqual(r_ch.status_code, 200)
        ch_d = r_ch.get_json()
        self.assertEqual(ch_d["symbol"], "NVDA")
        self.assertGreater(len(ch_d["bars"]), 100)
        self.assertGreater(len(ch_d["rs_line"]), 50)
        self.assertIn("ema10", ch_d)
        self.assertIn("sma50", ch_d)
        self.assertIn("contraction", ch_d)
        self.assertIn("contraction_score", ch_d["contraction"])
        self.assertIn("accum_score", ch_d["contraction"])
        self.assertIn("overlays", ch_d)
        for k in ("bb_upper", "bb_lower", "kc_upper", "kc_lower", "ols_upper", "ols_lower"):
            self.assertIn(k, ch_d["overlays"])

        r_fb = self.client.get("/api/chart/DTCR?fallback=VRT")
        self.assertEqual(r_fb.status_code, 200)
        fb_d = r_fb.get_json()
        self.assertEqual(fb_d["symbol"], "VRT")
        self.assertEqual(fb_d["fallback_from"], "DTCR")

        # /api/leaders returns ranked themes, industries, and 11 SPDR sectors with zero NaN
        r_lead = self.client.get("/api/leaders")
        self.assertEqual(r_lead.status_code, 200)
        raw_lead = r_lead.get_data(as_text=True)
        self.assertNotIn("NaN", raw_lead)
        lead_d = json.loads(raw_lead)
        self.assertGreaterEqual(len(lead_d["themes"]), 50)
        self.assertEqual(len(lead_d["sectors"]), 11)
        self.assertGreater(len(lead_d["industries"]), 100)
        self.assertIn("score", lead_d["themes"][0])
        self.assertIn("rs_rank", lead_d["themes"][0])
        self.assertIn("med_3m", lead_d["themes"][0])
        self.assertIn("med_6m", lead_d["themes"][0])
        self.assertIn("top_leaders", lead_d["themes"][0])
        # Verify cross-sectional RS Rank spans near 1..99 and separates Reclaiming/Pullback from Lagging
        rs_ranks = [t["rs_rank"] for t in lead_d["themes"] if t.get("rs_rank") is not None]
        self.assertGreaterEqual(max(rs_ranks), 95)
        self.assertLessEqual(min(rs_ranks), 5)
        health_vals = {t["health"] for t in lead_d["themes"]}
        self.assertTrue(health_vals <= {"Leading", "Reclaiming", "Confirming", "Pullback", "Mixed", "Lagging"})

        r_grp = self.client.get("/api/groups")
        self.assertEqual(r_grp.status_code, 200)
        g_data = r_grp.get_json()
        self.assertGreaterEqual(len(g_data["themes"]), 50)
        self.assertGreater(len(g_data["industries"]), 100)

        # Lookup VRT -> returns peer_groups health cards
        r_look = self.client.get("/api/lookup/VRT")
        self.assertEqual(r_look.status_code, 200)
        l_data = r_look.get_json()
        self.assertEqual(l_data["symbol"], "VRT")
        self.assertIn("Data Centers", l_data["themes"])
        self.assertTrue(len(l_data["peer_groups"]) >= 2)
        dc_card = next(pg for pg in l_data["peer_groups"] if pg["name"] == "Data Centers")
        self.assertIn("health", dc_card)
        self.assertIn("green_today", dc_card)
        self.assertIn("pct_above_sma50", dc_card)

        # Regression: cold-start /api/export on a theme must populate RS scores (stocks + proxy ETF)
        serve_themes._STOCK_RS_MAP.clear()
        serve_themes._STOCKS_UNIVERSE_CACHE = (None, None)
        r_mem = self.client.get("/api/export?themes=Memory&scope=active&include_etf=1")
        self.assertEqual(r_mem.status_code, 200)
        mem_rows = r_mem.get_json()["rows"]
        self.assertGreaterEqual(len(mem_rows), 5)
        for row in mem_rows:
            self.assertIsNotNone(row["rs_score"], f"Missing RS score for {row['symbol']} in Memory theme")
            self.assertGreaterEqual(row["rs_score"], 1)
            self.assertLessEqual(row["rs_score"], 99)

        # Proxy ETF automatically included at top of list & export when available (e.g. Semiconductors -> NASDAQ:SMH)
        r_semi = self.client.get("/api/export?themes=Semiconductors&scope=active&include_etf=1&sort_by=contraction_score")
        semi_d = r_semi.get_json()
        self.assertEqual(semi_d["rows"][0]["symbol"], "SMH")
        self.assertTrue(semi_d["rows"][0]["is_etf"])
        self.assertIn("contraction_score", semi_d["rows"][1])
        self.assertIn("accum_score", semi_d["rows"][1])
        self.assertIn("NASDAQ:SMH", semi_d["export_text"])

        # Peer sorting by accum_score desc, contraction_score asc, and combined coil_accum desc
        r_acc_sort = self.client.get("/api/export?themes=Cybersecurity&scope=active&include_etf=0&sort_by=accum_score&sort_dir=desc")
        self.assertEqual(r_acc_sort.status_code, 200)
        acc_vals = [r["accum_score"] for r in r_acc_sort.get_json()["rows"] if r.get("accum_score") is not None]
        self.assertGreater(len(acc_vals), 0)
        self.assertEqual(acc_vals, sorted(acc_vals, reverse=True))

        r_coil_asc = self.client.get("/api/export?themes=Cybersecurity&scope=active&include_etf=0&sort_by=contraction_score&sort_dir=asc")
        self.assertEqual(r_coil_asc.status_code, 200)
        coil_asc_vals = [r["contraction_score"] for r in r_coil_asc.get_json()["rows"] if r.get("contraction_score") is not None]
        self.assertGreater(len(coil_asc_vals), 0)
        self.assertEqual(coil_asc_vals, sorted(coil_asc_vals))

        r_combo = self.client.get("/api/export?themes=Cybersecurity&scope=active&include_etf=0&sort_by=coil_accum&sort_dir=desc")
        self.assertEqual(r_combo.status_code, 200)
        combo_vals = [
            0.5 * r["contraction_score"] + 0.5 * r["accum_score"]
            for r in r_combo.get_json()["rows"]
            if (not r.get("is_buyout_pin") and r.get("contraction_tier") != "Pinned" and r.get("contraction_score") is not None and r.get("accum_score") is not None)
        ]
        self.assertGreater(len(combo_vals), 0)
        self.assertEqual(combo_vals, sorted(combo_vals, reverse=True))
        # copy_text is always comma-separated without ### group headers
        self.assertNotIn("###", semi_d["copy_text"])
        self.assertNotIn("\n", semi_d["copy_text"])
        self.assertTrue(semi_d["copy_text"].startswith("NASDAQ:SMH, "))

        r_semi_no_etf = self.client.get("/api/export?themes=Semiconductors&scope=active&include_etf=0")
        self.assertNotIn("SMH", [r["symbol"] for r in r_semi_no_etf.get_json()["rows"]])

        # SPDR Sector export includes AMEX:XLK
        r_spdr = self.client.get("/api/export?sectors=XLK&scope=active&include_etf=1")
        spdr_d = r_spdr.get_json()
        self.assertEqual(spdr_d["rows"][0]["symbol"], "XLK")
        self.assertIn("AMEX:XLK", spdr_d["export_text"])

        # Regression: Pharma||Biotech||Transportation must return strictly valid JSON (zero NaN / nan:)
        r_multi = self.client.get("/api/export?themes=Pharma||Biotech||Transportation&scope=active&format=sections")
        self.assertEqual(r_multi.status_code, 200)
        raw_txt = r_multi.get_data(as_text=True)
        self.assertNotIn("NaN", raw_txt)
        self.assertNotIn("nan:", raw_txt.lower())
        m_data = json.loads(raw_txt)
        self.assertGreater(m_data["unique_count"], 50)
        self.assertIn("breadth", m_data)

        # Strict Peers narrows Data Centers to VRT's industry peers and pins VRT first
        r_full = self.client.get("/api/export?themes=Data Centers&scope=active&target=VRT&strict_industry=0&pin_target=1")
        r_strict = self.client.get("/api/export?themes=Data Centers&scope=active&target=VRT&strict_industry=1&pin_target=1")
        full_d = r_full.get_json()
        strict_d = r_strict.get_json()
        self.assertLess(strict_d["unique_count"], full_d["unique_count"])
        self.assertEqual(strict_d["rows"][0]["symbol"], "VRT")
        self.assertTrue(strict_d["rows"][0]["is_target"])

        # Comma & Download formats
        r_comma = self.client.get("/api/export?themes=Artificial Intelligence&scope=active&format=comma")
        self.assertEqual(r_comma.status_code, 200)
        self.assertNotIn("###", r_comma.get_json()["export_text"])
        self.assertIn("NASDAQ:NVDA", r_comma.get_json()["export_text"])

        r_dl = self.client.get("/api/export?themes=Quantum Computing&scope=all&download=1")
        self.assertEqual(r_dl.status_code, 200)
        self.assertIn("attachment; filename=", r_dl.headers.get("Content-Disposition", ""))
        self.assertIn("### Quantum Computing", r_dl.get_data(as_text=True))

    def test_undercut_low_filter_on_port_8794(self):
        """Verifies Pivot Low Undercut filter across Leading Stocks, Peers Export, Chart, and UI (Port 8794)."""
        # 1. HTML controls present and unchecked by default; negative thresholds allowed
        html = self.client.get("/").get_data(as_text=True)
        for el_id in ("ls-undercut-low", "ls-undercut-thr", "chk-peer-undercut-low", "inp-peer-undercut-thr", "sortLeadingStocks('uc_cur_depth_atr')", "sortPeers('uc_cur_depth_atr')"):
            self.assertIn(el_id, html)
        self.assertNotIn('id="ls-undercut-low" type="checkbox" checked', html)
        self.assertNotIn('id="chk-peer-undercut-low" type="checkbox" checked', html)

        # 2. _passes_undercut_filter unit cases (+ / 0 / - and already-undercut rejection)
        row_hit = {"uc_has_pivot_low": True, "uc_cur_depth_atr": 0.20, "uc_prev_max_depth_atr": -0.30}
        row_repeat = {"uc_has_pivot_low": True, "uc_cur_depth_atr": 0.40, "uc_prev_max_depth_atr": 0.15}
        row_near = {"uc_has_pivot_low": True, "uc_cur_depth_atr": -0.15, "uc_prev_max_depth_atr": -0.40}
        self.assertTrue(serve_themes._passes_undercut_filter(row_hit, True, 0.10))
        self.assertFalse(serve_themes._passes_undercut_filter(row_repeat, True, 0.10))
        self.assertTrue(serve_themes._passes_undercut_filter(row_near, True, -0.20))
        self.assertFalse(serve_themes._passes_undercut_filter(row_near, True, 0.0))

        # 3. /api/leading_stocks with undercut_low_only=true&undercut_threshold_atr=-0.5
        r_ls = self.client.get("/api/leading_stocks?min_rs=0&min_dvol_m=0&min_adr_pct=0&undercut_low_only=true&undercut_threshold_atr=-0.5")
        self.assertEqual(r_ls.status_code, 200)
        ls_rows = r_ls.get_json()["rows"]
        for r in ls_rows:
            self.assertTrue(r["uc_is_undercut"])
            self.assertTrue(r["uc_has_pivot_low"])
            self.assertGreaterEqual(r["uc_cur_depth_atr"], -0.5)
            prev_d = r.get("uc_prev_max_depth_atr")
            self.assertTrue(prev_d is None or prev_d < -0.5)

        # 4. /api/export with undercut_low_only=true&undercut_threshold_atr=-0.5
        r_exp = self.client.get("/api/export?themes=Semiconductors&scope=active&include_etf=0&undercut_low_only=true&undercut_threshold_atr=-0.5")
        self.assertEqual(r_exp.status_code, 200)
        for r in r_exp.get_json()["rows"]:
            self.assertTrue(r["uc_is_undercut"])
            self.assertTrue(r["uc_has_pivot_low"])
            self.assertGreaterEqual(r["uc_cur_depth_atr"], -0.5)

        # 5. /api/chart/NVDA includes undercut metadata
        r_ch = self.client.get("/api/chart/NVDA")
        self.assertEqual(r_ch.status_code, 200)
        ch_d = r_ch.get_json()
        self.assertIn("undercut", ch_d)
        self.assertIn("uc_has_pivot_low", ch_d["undercut"])
        self.assertIn("uc_cur_depth_atr", ch_d["undercut"])


if __name__ == "__main__":
    unittest.main()
