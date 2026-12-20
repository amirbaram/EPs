#!/usr/bin/env python3
"""tests/test_chart_nav_and_pan_across_apps.py — Regression tests ensuring consistent keyboard list
navigation, X-axis pan preservation, and right-side chart padding across all dashboard apps."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCAN_REPORT = Path("/Users/amirbaram/Downloads/scan/report.py")


class TestChartNavAndPanAcrossApps(unittest.TestCase):
    def test_all_list_apps_support_arrow_key_navigation(self):
        """Every list+chart dashboard must support ArrowDown/ArrowUp keyboard navigation."""
        apps = [
            ROOT / "serve_ep.py",
            ROOT / "serve_ep_tracker.py",
            ROOT / "serve_qm.py",
            ROOT / "serve_rs.py",
            ROOT / "serve_optimized_ep.py",
            ROOT / "serve_watchlist.py",
            ROOT / "serve_lbr.py",
            ROOT / "serve_luk.py",
            ROOT / "serve_custom_scanner.py",
            ROOT / "serve_themes.py",
            ROOT / "serve_setups.py",
            ROOT / "serve_hvc.py",
        ]
        if SCAN_REPORT.exists():
            apps.append(SCAN_REPORT)

        for app_path in apps:
            src = app_path.read_text(encoding="utf-8", errors="ignore")
            self.assertIn("ArrowDown", src, f"{app_path.name} missing ArrowDown keyboard navigation")
            self.assertIn("ArrowUp", src, f"{app_path.name} missing ArrowUp keyboard navigation")

    def test_all_lwc_apps_configure_right_offset_padding(self):
        """Every LightweightCharts app must configure rightOffset so Y-axis labels never hide the current bar."""
        lwc_apps = [
            ROOT / "serve_ep.py",
            ROOT / "serve_ep_tracker.py",
            ROOT / "serve_qm.py",
            ROOT / "serve_rs.py",
            ROOT / "serve_optimized_ep.py",
            ROOT / "serve_watchlist.py",
            ROOT / "serve_training_pivots.py",
            ROOT / "serve_lbr.py",
            ROOT / "serve_luk.py",
            ROOT / "serve_custom_scanner.py",
            ROOT / "serve_setups.py",
            ROOT / "serve_hvc.py",
        ]
        if SCAN_REPORT.exists():
            lwc_apps.append(SCAN_REPORT)

        for app_path in lwc_apps:
            src = app_path.read_text(encoding="utf-8", errors="ignore")
            self.assertIn("rightOffset", src, f"{app_path.name} missing rightOffset chart padding")

    def test_live_scanner_apps_preserve_xaxis_logical_range(self):
        """Live scanner/watchlist apps must preserve X-axis logical range across ticker switches."""
        live_apps = [
            ROOT / "serve_ep_tracker.py",
            ROOT / "serve_rs.py",
            ROOT / "serve_optimized_ep.py",
            ROOT / "serve_watchlist.py",
            ROOT / "serve_lbr.py",
            ROOT / "serve_luk.py",
            ROOT / "serve_custom_scanner.py",
            ROOT / "serve_setups.py",
            ROOT / "serve_hvc.py",
        ]
        if SCAN_REPORT.exists():
            live_apps.append(SCAN_REPORT)

        for app_path in live_apps:
            src = app_path.read_text(encoding="utf-8", errors="ignore")
            self.assertIn("getVisibleLogicalRange", src, f"{app_path.name} missing getVisibleLogicalRange")
            self.assertIn("setVisibleLogicalRange", src, f"{app_path.name} missing setVisibleLogicalRange")


if __name__ == "__main__":
    unittest.main()
