#!/usr/bin/env python3
"""tests/test_orchestrator.py — Regression tests for EP Data Orchestrator (Port 8784) & Desktop App bundle."""
import json
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve_orchestrator


class TestDataOrchestrator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        serve_orchestrator.app.config["TESTING"] = True
        cls.client = serve_orchestrator.app.test_client()
        cls.desktop_app = Path("/Users/amirbaram/Desktop/EP Data Orchestrator.app")

    def test_dashboard_home_page_renders_html(self):
        """Verifies GET / returns 200 and valid HTML with key UI sections and removed auto-update/ML controls."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("EP System Data Orchestrator", html)
        self.assertIn("Manual Pipeline Actions", html)
        self.assertIn("Core Institutional Databases Freshness Matrix", html)
        self.assertIn("Connected Dashboard Applications", html)
        self.assertIn("Daily Update Activity Logs", html)
        self.assertIn("Stop All Running", html)
        self.assertIn("Stop 8780 Scanner", html)
        self.assertIn("stopSingleServer(8780)", html)
        self.assertIn("Stop Scanner", html)
        self.assertIn("stopAllServers()", html)
        self.assertIn("stopSingleServer", html)
        self.assertIn("btn_export_strong_tv", html)
        self.assertIn("Export Strong TV List", html)
        self.assertIn("exportStrongTvList()", html)
        for removed in ("Automated Daily Scheduler", "Auto-Updater", "startDaemon", "stopDaemon"):
            self.assertNotIn(removed, html)

    def test_api_status_endpoint_structure(self):
        """Verifies GET /api/status returns cleaned telemetry without daemon, ML models, QM, or unused ports."""
        resp = self.client.get("/api/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertIn("now_et", data)
        self.assertIn("expected_eod", data)
        self.assertNotIn("daemon", data)

        # Databases matrix
        dbs = data.get("databases", {})
        self.assertEqual(set(dbs.keys()), {"bars", "ep", "rs", "themes"})
        for required_db in ["bars", "ep", "rs", "themes"]:
            db_item = dbs[required_db]
            self.assertIn("name", db_item)
            self.assertIn("path", db_item)
            self.assertIn("is_up_to_date", db_item)

        # Server ecosystem
        servers = data.get("servers", [])
        expected_ports = [8780, 8786, 8787, 8789, 8791, 8792, 8793, 8794, 8795, 8796, 8797, 8798, 8799]
        ports = [s["port"] for s in servers]
        self.assertEqual(ports, expected_ports)
        for unused in (8782, 8783, 8785, 8790):
            self.assertNotIn(unused, ports)

    def test_removed_daemon_routes_and_invalid_pipeline_jobs(self):
        """Verifies daemon endpoints are removed (404) and removed job types ('models', 'qm') are rejected (400)."""
        self.assertEqual(self.client.post("/api/daemon/start").status_code, 404)
        self.assertEqual(self.client.post("/api/daemon/stop").status_code, 404)

        for job_type in ("models", "qm"):
            r = self.client.post("/api/run_pipeline", json={"job_type": job_type})
            self.assertEqual(r.status_code, 400)
            self.assertEqual(r.get_json().get("status"), "error")

    def test_api_logs_endpoint(self):
        """Verifies GET /api/logs returns lines list."""
        resp = self.client.get("/api/logs?lines=20")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertEqual(data.get("status"), "ok")
        self.assertIsInstance(data.get("lines"), list)

    def test_macos_desktop_app_bundle_structure(self):
        """Verifies the macOS .app bundle on Desktop is fully formed."""
        self.assertTrue(self.desktop_app.exists(), "Desktop EP Data Orchestrator.app does not exist")
        contents = self.desktop_app / "Contents"
        self.assertTrue(contents.exists())
        info_plist = contents / "Info.plist"
        self.assertTrue(info_plist.exists())

        launcher = contents / "MacOS" / "EP Data Orchestrator"
        self.assertTrue(launcher.exists())
        self.assertTrue(os.access(launcher, os.X_OK), "Launcher script is not executable")

        icns = contents / "Resources" / "AppIcon.icns"
        self.assertTrue(icns.exists(), "AppIcon.icns does not exist in bundle")
        self.assertGreater(icns.stat().st_size, 50000, "AppIcon.icns is empty or corrupted")

        # Also check .command shortcut on desktop
        cmd_file = Path("/Users/amirbaram/Desktop/EP_Orchestrator.command")
        self.assertTrue(cmd_file.exists())
        self.assertTrue(os.access(cmd_file, os.X_OK))

    @patch("daily_update.reload_server")
    def test_api_reload_server_and_server_lifecycle(self, mock_reload):
        """Regression test: verifies /api/reload_server handles single servers cleanly,
        returns structured JSON without CORS/browser load failures, handles offline status,
        and /api/reload_all_servers aggregates results."""
        mock_reload.return_value = {"status": "reloaded", "port": 8789, "name": "Universal Watchlist Studio"}

        # 1. Missing port returns 400
        r_err = self.client.post("/api/reload_server", json={})
        self.assertEqual(r_err.status_code, 400)

        # 2. Port reload returns structured response (never crashes)
        r_8789 = self.client.post("/api/reload_server", json={"port": 8789})
        self.assertEqual(r_8789.status_code, 200)
        d_8789 = r_8789.get_json()
        self.assertIn("status", d_8789)
        self.assertEqual(d_8789["port"], 8789)

        # 3. Reload all servers returns 200 and maps each port
        r_all = self.client.post("/api/reload_all_servers")
        self.assertEqual(r_all.status_code, 200)
        d_all = r_all.get_json()
        self.assertEqual(d_all["status"], "ok")
        self.assertIn("8789", d_all["results"])

        # 4. CORS headers are present
        self.assertEqual(r_8789.headers.get("Access-Control-Allow-Origin"), "*")

    def test_api_stop_server_and_stop_all_servers(self):
        """Verifies /api/stop_server and /api/stop_all_servers stop running apps gracefully
        and protect port 8784 (Orchestrator self)."""
        # 1. Missing port returns 400
        r_err = self.client.post("/api/stop_server", json={})
        self.assertEqual(r_err.status_code, 400)

        # 2. Disallow stopping orchestrator port 8784 directly
        r_self = serve_orchestrator.stop_app_server(serve_orchestrator.PORT)
        self.assertEqual(r_self["status"], "error")
        self.assertIn("Cannot stop the Orchestrator itself", r_self["error"])

        # Disallow stopping port 8784 via API
        r_api_self = self.client.post("/api/stop_server", json={"port": serve_orchestrator.PORT})
        self.assertEqual(r_api_self.status_code, 200)
        self.assertEqual(r_api_self.get_json()["status"], "error")

        # 3. Stop single server (e.g. 8780 scanner app and 8786)
        with patch("serve_orchestrator.stop_app_server") as mock_stop:
            mock_stop.return_value = {"status": "stopped", "port": 8780, "pid": 44444}
            r_stop_8780 = self.client.post("/api/stop_server", json={"port": 8780})
            self.assertEqual(r_stop_8780.status_code, 200)
            self.assertEqual(r_stop_8780.get_json()["status"], "stopped")
            self.assertEqual(r_stop_8780.get_json()["port"], 8780)
            mock_stop.assert_called_with(8780)

            mock_stop.return_value = {"status": "stopped", "port": 8786, "pid": 12345}
            r_stop = self.client.post("/api/stop_server", json={"port": 8786})
            self.assertEqual(r_stop.status_code, 200)
            self.assertEqual(r_stop.get_json()["status"], "stopped")
            mock_stop.assert_called_with(8786)

        # 4. Stop all servers stops active apps and reports offline ones
        with patch("serve_orchestrator.get_pid_on_port") as mock_get_pid, \
             patch("serve_orchestrator.stop_app_server") as mock_stop_all:
            mock_get_pid.side_effect = lambda p: 9999 if p in (8786, 8787) else None
            mock_stop_all.side_effect = lambda p: {"status": "stopped", "port": p, "pid": 9999}
            r_stop_all = self.client.post("/api/stop_all_servers")
            self.assertEqual(r_stop_all.status_code, 200)
            d_all = r_stop_all.get_json()
            self.assertEqual(d_all["status"], "ok")
            stopped_ports = [x["port"] for x in d_all["stopped"]]
            self.assertIn(8786, stopped_ports)
            self.assertIn(8787, stopped_ports)
            self.assertNotIn(8784, stopped_ports)

    def test_all_target_servers_configured_in_orchestrator(self):
        """Regression test: every port in daily_update.TARGET_SERVERS must exist in APP_PORT_CONFIGS
        with an existing script_path, and unused ports (8782, 8783, 8785, 8790) must stay excluded."""
        import daily_update

        target_ports = [port for port, _ in daily_update.TARGET_SERVERS]
        self.assertIn(8792, target_ports)
        self.assertIn(8793, target_ports)
        self.assertIn(8797, target_ports)
        for unused in (8782, 8783, 8785, 8790):
            self.assertNotIn(unused, target_ports)
            self.assertNotIn(unused, serve_orchestrator.APP_PORT_CONFIGS)

        for port, _name in daily_update.TARGET_SERVERS:
            self.assertIn(
                port,
                serve_orchestrator.APP_PORT_CONFIGS,
                f"Port {port} is in daily_update.TARGET_SERVERS but missing from APP_PORT_CONFIGS",
            )
            cfg = serve_orchestrator.APP_PORT_CONFIGS[port]
            self.assertTrue(
                cfg["script_path"].exists(),
                f"Configured script for port {port} does not exist: {cfg['script_path']}",
            )

    def test_export_strong_tv_combo_endpoint(self):
        """Verifies /api/export_strong_tv combines Luk Leading + 8793 Bullish filtered by $Vol>$100M & ADR>3.5%."""
        r_json = self.client.get("/api/export_strong_tv?format=json")
        self.assertEqual(r_json.status_code, 200)
        d = r_json.get_json()
        self.assertEqual(d["status"], "ok")
        self.assertGreater(d["count"], 0)
        meta = d["meta"]
        self.assertEqual(meta["filtered_count"], d["count"])
        self.assertGreater(meta["luk_leading_count"], 0)
        self.assertNotIn("rs_gt_90_count", meta)
        self.assertGreater(meta["bullish_8793_count"], 0)

        valid_sources = {"Luk Leading", "8793 Bullish"}
        for it in d["items"]:
            self.assertGreater(float(it["dollar_vol_m"]), 100.0)
            self.assertGreater(float(it["adr_pct"]), 3.5)
            self.assertTrue(len(it.get("sources") or []) >= 1)
            self.assertTrue(set(it["sources"]).issubset(valid_sources))
            self.assertTrue(":" in it["tv_symbol"] or len(it["tv_symbol"]) >= 1)

        self.assertIn("### Strong TV Combo", d["tv_text"])
        self.assertIn("Luk Leading + 8793 Bullish", d["tv_text"])
        self.assertNotIn("8794 RS>", d["tv_text"])

        r_txt = self.client.get("/api/export_strong_tv")
        self.assertEqual(r_txt.status_code, 200)
        self.assertIn("text/plain", r_txt.content_type)
        self.assertIn('attachment; filename="strong_tv_combo_', r_txt.headers.get("Content-Disposition", ""))
        txt = r_txt.get_data(as_text=True)
        self.assertIn("### Strong TV Combo", txt)
        self.assertIn("Luk Leading + 8793 Bullish", txt)
        self.assertNotIn("8794 RS>", txt)

    def test_8797_hvc_reload_dataset_endpoint(self):
        """Verifies 8797 HVC Studio exposes /api/reload_dataset for 8784 orchestrator reloads."""
        import serve_hvc

        hvc_client = serve_hvc.app.test_client()
        r = hvc_client.post("/api/reload_dataset")
        self.assertEqual(r.status_code, 200)
        d = r.get_json()
        self.assertEqual(d["status"], "reloaded")
        self.assertEqual(d["port"], 8797)

    def test_clean_subprocess_env_strips_proxy_and_cert_vars(self):
        """Regression test: _clean_subprocess_env strips ephemeral proxy/cert vars while keeping app overrides."""
        fake_env = {
            "PATH": "/usr/bin",
            "HTTP_PROXY": "http://127.0.0.1:53623",
            "HTTPS_PROXY": "http://127.0.0.1:53623",
            "http_proxy": "http://127.0.0.1:53623",
            "SSL_CERT_FILE": "/tmp/proxy.pem",
            "CURL_CA_BUNDLE": "/tmp/proxy.pem",
            "REQUESTS_CA_BUNDLE": "/tmp/proxy.pem",
            "KEEP_ME": "yes",
        }
        with patch.dict(os.environ, fake_env, clear=True):
            cleaned = serve_orchestrator._clean_subprocess_env({"PORT": "8786"})
        for removed in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "SSL_CERT_FILE", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE"):
            self.assertNotIn(removed, cleaned)
        self.assertEqual(cleaned.get("KEEP_ME"), "yes")
        self.assertEqual(cleaned.get("PORT"), "8786")

    def test_ecosystem_status_uses_tcp_probe_not_http_get(self):
        """Regression test: _get_ecosystem_servers_status uses TCP socket connect instead of HTTP GET /."""
        from unittest.mock import MagicMock

        mock_sock = MagicMock()
        mock_sock.__enter__.return_value = mock_sock
        mock_sock.__exit__.return_value = False
        with patch("serve_orchestrator.socket.create_connection", return_value=mock_sock) as m_tcp, \
             patch.object(serve_orchestrator._LOCAL_OPENER, "open") as m_http, \
             patch("serve_orchestrator.get_pid_on_port", return_value=1234):
            rows = serve_orchestrator._get_ecosystem_servers_status()
        self.assertGreater(len(rows), 0)
        self.assertTrue(all(r["online"] for r in rows))
        self.assertEqual(m_tcp.call_count, len(rows))
        m_http.assert_not_called()


if __name__ == "__main__":
    unittest.main()
