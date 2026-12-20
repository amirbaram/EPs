"""End-to-end offline integration tests for serve_bookmap.py REST & WebSocket endpoints."""

import asyncio
import json
import socket
import threading
import time
import unittest
import urllib.request

import uvicorn
import websockets

import serve_bookmap


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestBookmapServerAndWS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.port = _free_port()
        cls.base = f"http://127.0.0.1:{cls.port}"
        config = uvicorn.Config(serve_bookmap.app, host="127.0.0.1", port=cls.port, log_level="warning")
        cls.server = uvicorn.Server(config)
        cls.thread = threading.Thread(target=cls.server.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 8.0
        while not cls.server.started and time.time() < deadline:
            time.sleep(0.05)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.thread.join(timeout=5.0)

    def _get(self, path: str):
        with urllib.request.urlopen(f"{self.base}{path}", timeout=5) as r:
            return r.status, r.read().decode("utf-8")

    def _post(self, path: str, body: dict):
        data = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_index_health_state_and_order_lifecycle(self):
        code, html = self._get("/")
        self.assertEqual(code, 200)
        self.assertIn("BM 8798", html)

        code, raw = self._get("/api/health")
        self.assertEqual(code, 200)
        health = json.loads(raw)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_exec_target"], "sim")

        code, raw = self._get("/api/state")
        st = json.loads(raw)
        self.assertEqual(st["symbol"], "MNQ")
        self.assertGreater(len(st["backfill"]["columns"]), 50)

        # Select equity symbol
        code, eq_st = self._post("/api/symbol/select", {"symbol": "NVDA"})
        self.assertEqual(code, 200)
        self.assertEqual(eq_st["symbol"], "NVDA")

        # Place bracket, modify, then flatten
        mid = eq_st["backfill"]["columns"][-1]["bbo_bid"]
        code, br = self._post(
            "/api/order/bracket",
            {
                "symbol": "NVDA",
                "action": "BUY",
                "qty": 10,
                "entry_type": "MKT",
                "stop_price": round(mid - 0.50, 2),
                "tp1_price": round(mid + 0.50, 2),
                "tp2_price": round(mid + 1.00, 2),
                "split_bracket": True,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(br["ok"])
        sl_leg = [o for o in br["orders"] if o["role"].startswith("SL")][0]
        code, mod = self._post(
            "/api/order/modify",
            {"order_id": sl_leg["order_id"], "symbol": "NVDA", "new_stop_price": round(mid - 0.25, 2)},
        )
        self.assertEqual(code, 200)
        self.assertEqual(mod["order"]["stop_price"], round(mid - 0.25, 2))

        code, flat = self._post("/api/order/action", {"symbol": "NVDA", "action": "flatten"})
        self.assertEqual(code, 200)
        self.assertEqual(flat["flattened_positions"], 1)

        # Auto-bracket action button with Fixed qty
        code, ab = self._post(
            "/api/order/action",
            {"symbol": "NVDA", "action": "join_bid", "qty": 4, "attach_bracket": True},
        )
        self.assertEqual(code, 200)
        self.assertTrue(ab["ok"])
        self.assertEqual(len(ab["orders"]), 6)

        # Sequential modify-batch on both SL legs
        sl_legs = [o for o in ab["orders"] if o["role"].startswith("SL")]
        self.assertEqual(len(sl_legs), 2)
        new_sl = round(mid - 0.30, 2)
        code, mb = self._post(
            "/api/order/modify-batch",
            {
                "modifications": [
                    {"order_id": o["order_id"], "symbol": "NVDA", "new_stop_price": new_sl}
                    for o in sl_legs
                ]
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(mb["ok"])
        self.assertEqual([o["stop_price"] for o in mb["orders"]], [new_sl, new_sl])

        # Force sync endpoint
        code, sy = self._post("/api/orders/sync", {})
        self.assertEqual(code, 200)
        self.assertTrue(sy["ok"])
        self.assertGreaterEqual(len(sy["orders"]), 2)

        self._post("/api/order/action", {"symbol": "NVDA", "action": "cancel_all"})

        # Switch back to MNQ cleanly
        self._post("/api/symbol/select", {"symbol": "MNQ"})

    def test_websocket_stream_hydration_and_frames(self):
        async def _check():
            uri = f"ws://127.0.0.1:{self.port}/ws/stream"
            async with websockets.connect(uri) as ws:
                first = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                self.assertEqual(first["type"], "init_state")
                self.assertIn("backfill", first["state"])
                # Wait briefly for a live coalesced market_frame (skipping any queued order/detector events)
                seen_market = False
                deadline = time.time() + 5.0
                while time.time() < deadline:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=5))
                    if msg.get("type") == "market_frame":
                        seen_market = True
                        self.assertIn("ofi", msg)
                        self.assertIn("tape", msg)
                        self.assertIn("book", msg)
                        break
                self.assertTrue(seen_market)

        asyncio.run(_check())

    def test_failed_ibkr_connect_reverts_to_replay_and_returns_400(self):
        import urllib.error

        body = json.dumps({
            "mode": "ibkr",
            "ibkr_target": "custom",
            "ibkr_host": "127.0.0.1",
            "ibkr_port": 1,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base}/api/connection/connect",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req, timeout=8)
        self.assertEqual(ctx.exception.code, 400)
        payload = json.loads(ctx.exception.read().decode("utf-8"))
        self.assertFalse(payload["ok"])
        self.assertIn("IBKR connection failed", payload["error"])
        self.assertEqual(payload["health"]["mode"], "replay")
        self.assertEqual(payload["health"]["active_data_source"], "replay")

    def test_cross_symbol_proxy_chart_nq_exec_mnq(self):
        code, st = self._post("/api/symbol/select", {"symbol": "NQ"})
        self.assertEqual(code, 200)
        self.assertEqual(st["symbol"], "NQ")
        self.assertEqual(st["exec_choices"], ["NQ", "MNQ"])

        code, pst = self._post("/api/symbol/exec-target", {"exec_symbol": "MNQ"})
        self.assertEqual(code, 200)
        self.assertEqual(pst["symbol"], "NQ")
        self.assertEqual(pst["exec_symbol"], "MNQ")
        self.assertEqual(pst["exec_instrument"]["multiplier"], 2.0)

        # Place risk-sized bracket without explicit qty/symbol -> routes to MNQ with 41 cts (12t * $2 = $6/ct, $250 risk)
        mid = pst["backfill"]["columns"][-1]["bbo_bid"]
        code, br = self._post(
            "/api/order/bracket",
            {
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": mid,
                "stop_price": round(mid - 3.0, 2),
                "split_bracket": True,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(br["ok"])
        entries = [o for o in br["orders"] if o["role"] == "ENTRY"]
        self.assertTrue(all(o["symbol"] == "MNQ" for o in br["orders"]))
        self.assertEqual(sum(o["qty"] for o in entries), 41)

        # Cleanup back to MNQ / MNQ
        self._post("/api/order/action", {"symbol": "MNQ", "action": "cancel_all"})
        self._post("/api/symbol/select", {"symbol": "MNQ"})


if __name__ == "__main__":
    unittest.main()
