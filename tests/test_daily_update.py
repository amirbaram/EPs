#!/usr/bin/env python3
"""tests/test_daily_update.py — Unit & Regression Tests for Daily Universe Retrieval Orchestrator."""

import datetime as dt
import os
import unittest
from unittest.mock import patch, MagicMock
from zoneinfo import ZoneInfo

import daily_update
import trading_calendar


class TestDailyUpdateOrchestrator(unittest.TestCase):
    def test_get_dataset_timestamps(self):
        """Verifies dataset timestamps inspection returns status for all 4 apps and datastore."""
        ts = daily_update.get_dataset_timestamps()
        self.assertIn("spy_bars_latest", ts)
        self.assertIn("rs_db_latest", ts)
        self.assertIn("ep_study_latest", ts)
        self.assertIn("qm_setups_latest", ts)
        self.assertIn("opt_strategy_latest", ts)
        self.assertIn("rs_sessions_count", ts)
        self.assertIn("ep_events_count", ts)
        self.assertIn("qm_setups_count", ts)
        self.assertIn("themes_latest", ts)
        self.assertIn("opt_strategy_count", ts)

        # Datastore and parquets should have non-empty dates
        self.assertIsNotNone(ts["spy_bars_latest"])
        self.assertGreater(ts["rs_sessions_count"], 0)
        self.assertGreater(ts["ep_events_count"], 0)
        self.assertGreater(ts["qm_setups_count"], 0)
        self.assertGreater(ts["opt_strategy_count"], 0)

    def test_get_next_run_time_weekday_schedule(self):
        """Verifies calculation of next run time on trading days and over weekends."""
        tz = ZoneInfo("America/New_York")

        # 1. Tuesday morning at 10:00 ET -> should schedule Tuesday 16:45 ET
        tue_morning = dt.datetime(2026, 10, 13, 10, 0, tzinfo=tz)
        next_run = daily_update.get_next_run_time("16:45", now_et=tue_morning)
        self.assertEqual(next_run.year, 2026)
        self.assertEqual(next_run.month, 10)
        self.assertEqual(next_run.day, 13)
        self.assertEqual(next_run.hour, 16)
        self.assertEqual(next_run.minute, 45)

        # 2. Tuesday evening at 17:30 ET -> should schedule Wednesday 16:45 ET
        tue_evening = dt.datetime(2026, 10, 13, 17, 30, tzinfo=tz)
        next_run = daily_update.get_next_run_time("16:45", now_et=tue_evening)
        self.assertEqual(next_run.day, 14)
        self.assertEqual(next_run.hour, 16)
        self.assertEqual(next_run.minute, 45)

        # 3. Friday evening at 18:00 ET -> should schedule Monday 16:45 ET (skip Sat/Sun)
        fri_evening = dt.datetime(2026, 10, 16, 18, 0, tzinfo=tz)
        next_run = daily_update.get_next_run_time("16:45", now_et=fri_evening)
        self.assertEqual(next_run.day, 19)  # Oct 19 is Monday
        self.assertEqual(next_run.weekday(), 0)  # Monday

    def test_reload_server_offline_handling(self):
        """Verifies reload_server gracefully handles offline servers without exceptions."""
        res = daily_update.reload_server(59999, "Dummy Offline Server")
        self.assertEqual(res["status"], "offline")
        self.assertEqual(res["port"], 59999)

    def test_daemon_lifecycle_checks(self):
        """Verifies PID file detection and cleanup."""
        # Non-existent or fake PID
        fake_pid = 999999
        daily_update.PID_FILE.write_text(str(fake_pid))
        try:
            running, pid = daily_update.is_daemon_running()
            # Since fake_pid is not a running process, is_daemon_running should detect stale PID and return False
            self.assertFalse(running)
            self.assertFalse(daily_update.PID_FILE.exists())
        finally:
            daily_update.PID_FILE.unlink(missing_ok=True)

    @patch("daily_update.datastore.update_daily")
    @patch("daily_update.update_rs_database.update_database")
    @patch("daily_update.ep_updater.update_pipeline")
    @patch("daily_update.update_qm_database.run_update")
    @patch("daily_update.sim_optimized_ep_strategy.run_optimization")
    @patch("daily_update.build_perf_history.build")
    @patch("daily_update.thematic_engine.get_thematic_engine")
    @patch("daily_update.update_pivot_models_if_needed")
    @patch("daily_update.serve_watchlist.sync_tier1_ep_watchlist")
    @patch("build_luk_watchlists.run_luk_pipeline")
    @patch("daily_update.reload_server")
    def test_run_pipeline_orchestration(
        self,
        mock_reload,
        mock_luk,
        mock_sync_wl,
        mock_pivot_maint,
        mock_thematic,
        mock_perf,
        mock_opt,
        mock_qm,
        mock_ep,
        mock_rs,
        mock_bars,
    ):
        """Verifies proper execution order and summary payload of run_pipeline."""
        mock_rs.return_value = True
        mock_qm.return_value = True
        mock_reload.return_value = {"status": "reloaded"}
        mock_pivot_maint.return_value = {"status": "up_to_date"}
        mock_sync_wl.return_value = {"status": "ok", "total_items": 20, "new_items_added": 0}
        mock_luk.return_value = {
            "counts": {"consider_long": 10, "consider_short": 5},
            "market_regime": {"regime": "ROTATIONAL_MIXED", "breadth_ratio": 50.0},
        }

        with patch("fcntl.flock"):
            res = daily_update.run_pipeline(full_bars=False, force=False, skip_download=False)

        self.assertTrue(res["success"])
        self.assertIn("bars_download", res["steps"])
        self.assertIn("rs_database", res["steps"])
        self.assertIn("ep_study", res["steps"])
        self.assertIn("optimized_ep_strategy", res["steps"])
        self.assertIn("thematic_engine", res["steps"])
        self.assertIn("tier1_watchlist", res["steps"])
        self.assertIn("martin_luk_watchlists", res["steps"])
        self.assertNotIn("qm_setups", res["steps"])
        self.assertNotIn("pivot_models", res["steps"])
        self.assertEqual(len(res["server_reloads"]), len(daily_update.TARGET_SERVERS))
        self.assertIn("8787", res["server_reloads"])
        target_ports = [p for p, _ in daily_update.TARGET_SERVERS]
        for unused in (8782, 8783, 8785, 8790):
            self.assertNotIn(unused, target_ports)

        # Verify calls occurred in correct sequence and removed QM/ML steps were skipped
        mock_bars.assert_called_once_with(full=False)
        mock_rs.assert_called_once_with(force=False)
        mock_ep.assert_called_once_with(skip_download=True, full_download=False, dry_run=False)
        mock_qm.assert_not_called()
        mock_pivot_maint.assert_not_called()
        mock_opt.assert_called_once()
        self.assertEqual(mock_reload.call_count, len(daily_update.TARGET_SERVERS))

    def test_reload_server_uses_proxy_bypass_opener(self):
        """Regression test: reload_server uses _LOCAL_OPENER (ProxyHandler({})) instead of default urlopen."""
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_resp.read.return_value = b'{"status": "reloaded"}'
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False
        with patch.object(daily_update._LOCAL_OPENER, "open", return_value=mock_resp) as m_open:
            res = daily_update.reload_server(8789, "Watchlist Studio")
        self.assertEqual(res["status"], "reloaded")
        m_open.assert_called_once()

    def test_repair_missing_settled_close_and_clamping(self):
        """Regression test: recovers trailing Close=NaN via regularMarketPrice only when settled."""
        import numpy as np
        import pandas as pd
        import datastore

        tz = ZoneInfo("America/New_York")
        rmt_dec15 = int(dt.datetime(2026, 12, 15, 16, 0, tzinfo=tz).timestamp())
        idx = pd.to_datetime(["2026-12-14", "2026-12-15"])
        df_raw = pd.DataFrame(
            {
                "Open": [100.0, 102.0],
                "High": [105.0, 104.0],
                "Low": [99.0, 100.5],
                "Close": [101.0, np.nan],
                "Adj Close": [50.5, np.nan],
                "Volume": [1_000_000, 1_500_000],
            },
            index=idx,
        )
        meta = {
            "regularMarketPrice": 103.25,
            "regularMarketTime": rmt_dec15,
            "exchangeTimezoneName": "America/New_York",
        }

        # 1. Recovers 2026-12-15 Close and preserves Adj Close/Close adjustment on prior row
        repaired = datastore._repair_missing_settled_close(df_raw, meta, end=None)
        norm = datastore._normalize(repaired)
        self.assertEqual(len(norm), 2)
        self.assertAlmostEqual(float(norm.loc["2026-12-14", "close"]), 50.5)
        self.assertAlmostEqual(float(norm.loc["2026-12-15", "close"]), 103.25)

        # 2. Does NOT fill when `end` clamps 2026-12-15 (e.g. during live US session)
        clamped = datastore._repair_missing_settled_close(df_raw, meta, end=dt.date(2026, 12, 15))
        norm_clamped = datastore._normalize(clamped)
        self.assertEqual(len(norm_clamped), 1)
        self.assertEqual(str(norm_clamped.index[-1].date()), "2026-12-14")

        # 3. Does NOT fill when regularMarketTime date does not match bar_date
        wrong_meta = dict(meta, regularMarketTime=int(dt.datetime(2026, 12, 14, 16, 0, tzinfo=tz).timestamp()))
        mismatch = datastore._repair_missing_settled_close(df_raw, wrong_meta, end=None)
        norm_mismatch = datastore._normalize(mismatch)
        self.assertEqual(len(norm_mismatch), 1)

    def test_needs_close_repair_detection(self):
        """Verifies _needs_close_repair detects Close=NaN with Volume>0 and ignores valid bars."""
        import numpy as np
        import pandas as pd
        import datastore

        idx = pd.to_datetime(["2026-12-14", "2026-12-15"])
        bad = pd.DataFrame(
            {"Open": [100.0, 102.0], "High": [105.0, 104.0], "Low": [99.0, 100.5], "Close": [101.0, np.nan], "Volume": [1000, 2000]},
            index=idx,
        )
        good = bad.copy()
        good.loc["2026-12-15", "Close"] = 103.0
        self.assertTrue(datastore._needs_close_repair(bad))
        self.assertFalse(datastore._needs_close_repair(good))

    def test_run_pipeline_defaults_active_universe(self):
        """Verifies run_pipeline defaults full_bars=False for fast low-memory daily updates."""
        import inspect
        sig = inspect.signature(daily_update.run_pipeline)
        self.assertIs(sig.parameters["full_bars"].default, False)

    def test_build_perf_history_incremental_slice_parity(self):
        """Verifies incremental load_from slicing produces exact same returns >= cut as full history."""
        import numpy as np
        import pandas as pd
        import build_perf_history as bph

        dates = pd.bdate_range("2024-01-02", "2026-04-30")
        rng = np.random.default_rng(42)
        prices = 100.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
        full_series = pd.Series(prices, index=dates)

        cut = pd.Timestamp("2026-03-16")
        load_from = min(pd.Timestamp(year=cut.year - 1, month=12, day=1), cut - pd.Timedelta(days=140))
        sliced_series = full_series.loc[full_series.index >= load_from]

        ret_full = bph.symbol_returns(full_series)
        ret_sliced = bph.symbol_returns(sliced_series)
        for metric in bph.METRICS:
            s_full = ret_full[metric].loc[ret_full[metric].index >= cut]
            s_sliced = ret_sliced[metric].loc[ret_sliced[metric].index >= cut]
            pd.testing.assert_series_equal(s_full, s_sliced)


if __name__ == "__main__":
    unittest.main()
