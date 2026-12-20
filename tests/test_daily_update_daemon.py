"""Regression tests for daily_update.py daemon memory-isolation & orphan cleanup."""
from __future__ import annotations

import inspect
import unittest
from unittest.mock import MagicMock, patch

import daily_update


class TestDailyUpdateDaemonIsolation(unittest.TestCase):
    def test_run_pipeline_subprocess_builds_once_command(self):
        mock_proc = MagicMock(returncode=0)
        with patch("daily_update.subprocess.run", return_value=mock_proc) as m_run:
            rc = daily_update._run_pipeline_subprocess(
                full_bars=True, force=True, retrain_models=True
            )
        self.assertEqual(rc, 0)
        cmd = m_run.call_args[0][0]
        self.assertIn("--once", cmd)
        self.assertIn("--full-bars", cmd)
        self.assertIn("--force", cmd)
        self.assertIn("--retrain-models", cmd)
        self.assertNotIn("--daemon", cmd)

    def test_run_pipeline_subprocess_active_only_flag(self):
        mock_proc = MagicMock(returncode=0)
        with patch("daily_update.subprocess.run", return_value=mock_proc) as m_run:
            rc = daily_update._run_pipeline_subprocess(
                full_bars=False, force=False, retrain_models=False
            )
        self.assertEqual(rc, 0)
        cmd = m_run.call_args[0][0]
        self.assertIn("--once", cmd)
        self.assertIn("--active-only", cmd)
        self.assertNotIn("--full-bars", cmd)

    def test_run_daemon_uses_subprocess_not_in_process_pipeline(self):
        src = inspect.getsource(daily_update.run_daemon)
        self.assertIn("_run_pipeline_subprocess(", src)
        self.assertNotIn("run_pipeline(", src)
        self.assertIn("_find_all_daemon_pids()", src)


if __name__ == "__main__":
    unittest.main()
