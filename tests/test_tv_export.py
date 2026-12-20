#!/usr/bin/env python3
"""tests/test_tv_export.py — Regression tests for TradingView symbol normalization & 8792/8796 exports."""
from __future__ import annotations

import unittest

import build_luk_watchlists
import serve_setups
import tv_export


class TestTradingViewExport(unittest.TestCase):
    """Verifies clean TradingView prefixes, round-trip datastore mapping, and 8792/8796 export endpoints."""

    def test_format_tv_symbol_normalization(self):
        """Standard exchanges pass through; NYSEARCA/BATS/NaN ETFs and share classes normalize cleanly."""
        exch_map = {
            "NVDA": "NASDAQ",
            "JPM": "NYSE",
            "TMP": "AMEX",
            "XBI": "AMEX",
            "BATS_SYM": "AMEX",
        }
        self.assertEqual(tv_export.format_tv_symbol("NVDA", exchange_map=exch_map), "NASDAQ:NVDA")
        self.assertEqual(tv_export.format_tv_symbol("JPM", exchange_map=exch_map), "NYSE:JPM")
        self.assertEqual(tv_export.format_tv_symbol("TMP", exchange_map=exch_map), "AMEX:TMP")

        # Live universe.csv check for NYSEARCA -> AMEX, NaN ETFs, and explicit overrides
        self.assertEqual(tv_export.format_tv_symbol("XBI"), "AMEX:XBI")
        self.assertEqual(tv_export.format_tv_symbol("XLY"), "AMEX:XLY")
        self.assertEqual(tv_export.format_tv_symbol("XLU"), "AMEX:XLU")
        self.assertEqual(tv_export.format_tv_symbol("XLP"), "AMEX:XLP")
        self.assertEqual(tv_export.format_tv_symbol("XLV"), "AMEX:XLV")
        self.assertEqual(tv_export.format_tv_symbol("XLB"), "AMEX:XLB")

        self.assertEqual(tv_export.format_tv_symbol("BUG"), "NASDAQ:BUG")
        self.assertEqual(tv_export.format_tv_symbol("CIBR"), "NASDAQ:CIBR")
        self.assertEqual(tv_export.format_tv_symbol("TLT"), "NASDAQ:TLT")

        self.assertEqual(tv_export.format_tv_symbol("RSP"), "AMEX:RSP")
        self.assertEqual(tv_export.format_tv_symbol("EWZ"), "AMEX:EWZ")
        self.assertEqual(tv_export.format_tv_symbol("IHI"), "AMEX:IHI")
        self.assertEqual(tv_export.format_tv_symbol("USO"), "AMEX:USO")

        self.assertEqual(tv_export.format_tv_symbol("BRK-B"), "NYSE:BRK.B")
        self.assertEqual(tv_export.format_tv_symbol("BRK-A"), "NYSE:BRK.A")
        self.assertEqual(tv_export.format_tv_symbol("CBOE"), "CBOE:CBOE")
        self.assertEqual(tv_export.format_tv_symbol("BTC-USD"), "COINBASE:BTCUSD")

        # Unknown / missing exchange falls back to bare symbol (never nan: or NYSEARCA:)
        unknown = tv_export.format_tv_symbol("ZZZZ_UNKNOWN_TEST", exchange_map=exch_map)
        self.assertEqual(unknown, "ZZZZ_UNKNOWN_TEST")
        self.assertNotIn("nan:", unknown.lower())
        self.assertNotIn("NYSEARCA:", unknown)

    def test_to_datastore_symbol_roundtrip(self):
        """TradingView-formatted symbols convert back to datastore ticker convention."""
        self.assertEqual(tv_export.to_datastore_symbol("NYSE:BRK.B"), "BRK-B")
        self.assertEqual(tv_export.to_datastore_symbol("NYSE:BRK.A"), "BRK-A")
        self.assertEqual(tv_export.to_datastore_symbol("AMEX:XBI"), "XBI")
        self.assertEqual(tv_export.to_datastore_symbol("COINBASE:BTCUSD"), "BTC-USD")

    def test_build_tv_watchlist_text_grouping_and_dedupe(self):
        """Groups by primary theme with General/Other last, deduplicates, and omits invalid prefixes."""
        items = [
            {"symbol": "NVDA", "theme": "AI Semiconductors, Cloud", "sector": "Semiconductors"},
            {"symbol": "NVDA", "theme": "AI Semiconductors", "sector": "Semiconductors"},
            {"symbol": "BRK-B", "theme": "--", "sector": "Insurance - Diversified"},
            {"symbol": "XBI", "theme": "", "sector": "Unassigned"},
            {"symbol": "BUG", "theme": "Cybersecurity", "sector": ""},
            {"symbol": "UNKNOWN_XYZ", "theme": "", "sector": ""},
        ]
        txt = tv_export.build_tv_watchlist_text(items, header_comment="Test Header", group_by_theme=True)
        self.assertIn("### Test Header", txt)
        self.assertIn("### AI Semiconductors", txt)
        self.assertIn("### Insurance - Diversified", txt)
        self.assertIn("### Cybersecurity", txt)
        self.assertIn("### General / Other", txt)
        self.assertIn("NYSE:BRK.B", txt)
        self.assertIn("AMEX:XBI", txt)
        self.assertIn("NASDAQ:BUG", txt)
        self.assertNotIn("nan:", txt.lower())
        self.assertNotIn("NYSEARCA:", txt)
        # Deduplicated NVDA
        self.assertEqual(txt.count("NASDAQ:NVDA"), 1)
        # General / Other placed last
        self.assertGreater(txt.index("### General / Other"), txt.index("### AI Semiconductors"))

    def test_8792_load_and_evaluate_brk_b_roundtrip(self):
        """8792 load_and_evaluate_symbol handles NYSE:BRK.B round-trip to BRK-B cleanly."""
        ev = build_luk_watchlists.load_and_evaluate_symbol("NYSE:BRK.B")
        if ev is not None:
            self.assertEqual(ev["symbol"], "BRK-B")
            self.assertEqual(ev["full_symbol"], "NYSE:BRK.B")

    def test_8796_tv_export_endpoints_and_ui(self):
        """8796 exposes tv_symbol on /api/setups, /api/export_tv, and export buttons in HTML."""
        client = serve_setups.app.test_client()

        res_api = client.get("/api/setups?setup=uptrend&min_dvol_m=100")
        self.assertEqual(res_api.status_code, 200)
        payload = res_api.get_json()
        self.assertIn("items", payload)
        for it in payload["items"]:
            tv_sym = it.get("tv_symbol", "")
            self.assertTrue(tv_sym)
            self.assertNotIn("nan:", tv_sym.lower())
            self.assertNotIn("NYSEARCA:", tv_sym)
            self.assertNotIn("BATS:", tv_sym)

        res_exp = client.get("/api/export_tv?setup=uptrend&min_dvol_m=100")
        self.assertEqual(res_exp.status_code, 200)
        self.assertIn("text/plain", res_exp.content_type)
        self.assertIn("attachment; filename=", res_exp.headers.get("Content-Disposition", ""))
        body = res_exp.get_data(as_text=True)
        self.assertIn("### 8796 Uptrend", body)
        self.assertNotIn("nan:", body.lower())
        self.assertNotIn("NYSEARCA:", body)
        self.assertNotIn("BATS:", body)

        res_html = client.get("/")
        self.assertEqual(res_html.status_code, 200)
        html = res_html.get_data(as_text=True)
        self.assertIn("copyTradingViewList", html)
        self.assertIn("downloadTradingViewTxt", html)


if __name__ == "__main__":
    unittest.main()
