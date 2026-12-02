#!/usr/bin/env python3
"""tests/test_ep_tracker_cache.py — Regression tests for stale cache auto-rescan in serve_ep_tracker.py."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve_ep_tracker


def _sample_event(symbol: str, event_date: str, scanned_as_of: str | None = None) -> dict:
    ev = {
        "symbol": symbol,
        "event_date": event_date,
        "dvol_m": 100.0,
        "rvol": 3.5,
        "sector": "Technology",
        "trader_archetype": "Pinnacle Elite",
        "t2_info": {},
    }
    if scanned_as_of is not None:
        ev["scanned_as_of"] = scanned_as_of
    return ev


class TestEPTrackerCacheFreshness(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.orig_cache_path = serve_ep_tracker.CACHE_PATH
        self.orig_data = serve_ep_tracker.TRACKER_DATA
        self.orig_as_of = serve_ep_tracker._TRACKER_AS_OF
        self.orig_mtime = serve_ep_tracker._LAST_SPY_MTIME

        serve_ep_tracker.CACHE_PATH = Path(self.tmpdir.name) / "tracker_eps.json"
        serve_ep_tracker.TRACKER_DATA = []
        serve_ep_tracker._TRACKER_AS_OF = None
        serve_ep_tracker._LAST_SPY_MTIME = None

    def tearDown(self):
        serve_ep_tracker.CACHE_PATH = self.orig_cache_path
        serve_ep_tracker.TRACKER_DATA = self.orig_data
        serve_ep_tracker._TRACKER_AS_OF = self.orig_as_of
        serve_ep_tracker._LAST_SPY_MTIME = self.orig_mtime
        self.tmpdir.cleanup()

    def test_stale_disk_cache_triggers_auto_rescan(self):
        """Legacy/stale cache (2026-10-23) must auto-rescan when latest market bars are 2026-11-30."""
        stale = [_sample_event("AMT", "2026-10-23")]
        serve_ep_tracker.CACHE_PATH.write_text(json.dumps(stale))

        fresh = [_sample_event("NVDA", "2026-11-30")]
        with patch.object(serve_ep_tracker, "_latest_market_bar_date", return_value="2026-11-30"), \
             patch.object(serve_ep_tracker, "_spy_bar_mtime", return_value=1000.0), \
             patch.object(serve_ep_tracker, "scan_recent_eps", return_value=fresh) as mock_scan, \
             patch.object(serve_ep_tracker, "load_ep_catalysts", return_value={}), \
             patch.object(serve_ep_tracker, "load_sec_filings", return_value={}):
            res = serve_ep_tracker.get_tracker_data(force_rescan=False)

        mock_scan.assert_called_once()
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["symbol"], "NVDA")
        self.assertEqual(res[0]["scanned_as_of"], "2026-11-30")

    def test_fresh_disk_cache_is_reused_without_rescan(self):
        """Fresh cache matching latest market bar date should load directly without rescanning."""
        cached = [_sample_event("AAPL", "2026-11-28", scanned_as_of="2026-11-30")]
        serve_ep_tracker.CACHE_PATH.write_text(json.dumps(cached))

        with patch.object(serve_ep_tracker, "_latest_market_bar_date", return_value="2026-11-30"), \
             patch.object(serve_ep_tracker, "_spy_bar_mtime", return_value=1000.0), \
             patch.object(serve_ep_tracker, "scan_recent_eps") as mock_scan, \
             patch.object(serve_ep_tracker, "load_ep_catalysts", return_value={}), \
             patch.object(serve_ep_tracker, "load_sec_filings", return_value={}):
            res = serve_ep_tracker.get_tracker_data(force_rescan=False)

        mock_scan.assert_not_called()
        self.assertEqual(res[0]["symbol"], "AAPL")
        self.assertEqual(res[0]["scanned_as_of"], "2026-11-30")

    def test_in_memory_cache_rescans_when_spy_bars_advance(self):
        """Running server must auto-rescan when SPY.parquet mtime changes and bar date advances."""
        serve_ep_tracker.TRACKER_DATA = [_sample_event("AAPL", "2026-11-28", scanned_as_of="2026-11-30")]
        serve_ep_tracker._TRACKER_AS_OF = "2026-11-30"
        serve_ep_tracker._LAST_SPY_MTIME = 1000.0

        fresh = [_sample_event("MSFT", "2026-12-01")]
        with patch.object(serve_ep_tracker, "_latest_market_bar_date", return_value="2026-12-01"), \
             patch.object(serve_ep_tracker, "_spy_bar_mtime", return_value=2000.0), \
             patch.object(serve_ep_tracker, "scan_recent_eps", return_value=fresh) as mock_scan, \
             patch.object(serve_ep_tracker, "load_ep_catalysts", return_value={}), \
             patch.object(serve_ep_tracker, "load_sec_filings", return_value={}):
            res = serve_ep_tracker.get_tracker_data(force_rescan=False)

        mock_scan.assert_called_once()
        self.assertEqual(res[0]["symbol"], "MSFT")
        self.assertEqual(res[0]["scanned_as_of"], "2026-12-01")


if __name__ == "__main__":
    unittest.main()
