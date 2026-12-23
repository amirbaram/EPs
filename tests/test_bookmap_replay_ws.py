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
        self.assertEqual(st["exec_choices"], ["NQ", "MNQ", "NNQ"])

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

    def test_multi_target_proxy_metals_quantization_and_memory(self):
        import math
        from bookmap.config import execution_symbol_choices, resolve_instrument

        # 1. Proxy group choices
        self.assertEqual(execution_symbol_choices("NQ"), ["NQ", "MNQ", "NNQ"])
        self.assertEqual(execution_symbol_choices("ES"), ["ES", "MES", "NES"])
        self.assertEqual(execution_symbol_choices("GC"), ["GC", "MGC", "1OZ"])
        self.assertEqual(execution_symbol_choices("SI"), ["SI", "SIL", "SIC"])
        self.assertEqual(execution_symbol_choices("1OZ"), ["1OZ", "GC", "MGC"])
        self.assertEqual(execution_symbol_choices("SIC"), ["SIC", "SI", "SIL"])

        # 2. Instrument specs & micro flags (including CME E-nano NNQ & NES)
        nnq = resolve_instrument("NNQ")
        nes = resolve_instrument("NES")
        si = resolve_instrument("SI")
        sil = resolve_instrument("SIL")
        sic = resolve_instrument("SIC")
        oz = resolve_instrument("1OZ")
        self.assertEqual((nnq.min_tick, nnq.multiplier, nnq.is_micro_future), (0.50, 0.20, True))
        self.assertEqual((nes.min_tick, nes.multiplier, nes.is_micro_future), (0.50, 0.50, True))
        self.assertEqual((si.min_tick, si.multiplier, si.is_micro_future), (0.005, 5000.0, False))
        self.assertEqual((sil.min_tick, sil.multiplier, sil.is_micro_future), (0.005, 1000.0, True))
        self.assertEqual((sic.min_tick, sic.multiplier, sic.is_micro_future), (0.01, 100.0, True))
        self.assertEqual((oz.min_tick, oz.multiplier, oz.is_micro_future), (0.25, 1.0, True))

        # 2b. Chart NQ (0.25 tick) -> Exec NNQ (0.50 tick, mult=0.20) & ES -> NES (0.50 tick, mult=0.50)
        code, st_nq = self._post("/api/symbol/select", {"symbol": "NQ"})
        self.assertEqual(code, 200)
        self.assertEqual(st_nq["exec_choices"], ["NQ", "MNQ", "NNQ"])
        code, pst_nnq = self._post("/api/symbol/exec-target", {"exec_symbol": "NNQ"})
        self.assertEqual(code, 200)
        mid_nq = float(pst_nnq["backfill"]["columns"][-1]["bbo_bid"])
        base_nnq = round(mid_nq / 0.50) * 0.50
        code, br_nnq = self._post(
            "/api/order/bracket",
            {
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": round(base_nnq + 0.25, 2),
                "stop_price": round(base_nnq - 5.75, 2),
                "split_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"NNQ bracket failed: {br_nnq}")
        self.assertTrue(all(o["symbol"] == "NNQ" for o in br_nnq["orders"]))
        nnq_ep = float([o for o in br_nnq["orders"] if o["role"] == "ENTRY"][0]["limit_price"])
        nnq_sp = float([o for o in br_nnq["orders"] if o["order_type"] == "STP"][0]["stop_price"])
        self.assertAlmostEqual(nnq_ep / 0.50, round(nnq_ep / 0.50), places=6)
        self.assertAlmostEqual(nnq_sp / 0.50, round(nnq_sp / 0.50), places=6)
        self._post("/api/order/action", {"symbol": "NNQ", "action": "cancel_all"})

        code, st_es = self._post("/api/symbol/select", {"symbol": "ES"})
        self.assertEqual(code, 200)
        self.assertEqual(st_es["exec_choices"], ["ES", "MES", "NES"])
        code, pst_nes = self._post("/api/symbol/exec-target", {"exec_symbol": "NES"})
        self.assertEqual(code, 200)
        mid_es = float(pst_nes["backfill"]["columns"][-1]["bbo_bid"])
        base_nes = round(mid_es / 0.50) * 0.50
        code, br_nes = self._post(
            "/api/order/bracket",
            {
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": round(base_nes + 0.25, 2),
                "stop_price": round(base_nes - 2.75, 2),
                "split_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"NES bracket failed: {br_nes}")
        self.assertTrue(all(o["symbol"] == "NES" for o in br_nes["orders"]))
        nes_ep = float([o for o in br_nes["orders"] if o["role"] == "ENTRY"][0]["limit_price"])
        nes_sp = float([o for o in br_nes["orders"] if o["order_type"] == "STP"][0]["stop_price"])
        self.assertAlmostEqual(nes_ep / 0.50, round(nes_ep / 0.50), places=6)
        self.assertAlmostEqual(nes_sp / 0.50, round(nes_sp / 0.50), places=6)
        self._post("/api/order/action", {"symbol": "NES", "action": "cancel_all"})

        # 3. Chart GC (0.10 tick) -> Exec 1OZ (0.25 tick, mult=1.0, micro cap=100)
        code, st_gc = self._post("/api/symbol/select", {"symbol": "GC"})
        self.assertEqual(code, 200)
        self.assertEqual(st_gc["exec_choices"], ["GC", "MGC", "1OZ"])
        code, pst_oz = self._post("/api/symbol/exec-target", {"exec_symbol": "1OZ"})
        self.assertEqual(code, 200)
        self.assertEqual(pst_oz["exec_symbol"], "1OZ")
        mid_gc = float(pst_oz["backfill"]["columns"][-1]["bbo_bid"])
        base_oz = round(mid_gc / 0.25) * 0.25
        # Submit deliberately off-grid 0.10 GC prices -> server MUST quantize to 0.25 1OZ ticks
        code, br_oz = self._post(
            "/api/order/bracket",
            {
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": round(base_oz + 0.10, 2),
                "stop_price": round(base_oz - 2.40, 2),
                "split_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"1OZ bracket failed: {br_oz}")
        self.assertTrue(all(o["symbol"] == "1OZ" for o in br_oz["orders"]))
        oz_entries = [o for o in br_oz["orders"] if o["role"] == "ENTRY"]
        oz_stops = [o for o in br_oz["orders"] if o["order_type"] == "STP"]
        ep_oz = float(oz_entries[0]["limit_price"])
        sp_oz = float(oz_stops[0]["stop_price"])
        self.assertAlmostEqual(ep_oz / 0.25, round(ep_oz / 0.25), places=6)
        self.assertAlmostEqual(sp_oz / 0.25, round(sp_oz / 0.25), places=6)
        exp_oz_qty = min(100, max(2, math.floor((250.0 / (abs(ep_oz - sp_oz) * 1.0)) + 1e-9)))
        self.assertEqual(sum(o["qty"] for o in oz_entries), exp_oz_qty)
        self._post("/api/order/action", {"symbol": "1OZ", "action": "cancel_all"})

        # 4. Chart SI (0.005 tick) -> Exec SIC (0.01 tick, mult=100.0) & SIL (0.005 tick, mult=1000.0)
        code, st_si = self._post("/api/symbol/select", {"symbol": "SI"})
        self.assertEqual(code, 200)
        self.assertEqual(st_si["exec_choices"], ["SI", "SIL", "SIC"])

        code, pst_sil = self._post("/api/symbol/exec-target", {"exec_symbol": "SIL"})
        self.assertEqual(code, 200)
        mid_si = float(pst_sil["backfill"]["columns"][-1]["bbo_bid"])
        code, br_sil = self._post(
            "/api/order/bracket",
            {
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": round(mid_si, 3),
                "stop_price": round(mid_si - 0.05, 3),  # $50/ct risk -> 5 cts for $250 risk
                "split_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"SIL bracket failed: {br_sil}")
        self.assertTrue(all(o["symbol"] == "SIL" for o in br_sil["orders"]))
        sil_entries = [o for o in br_sil["orders"] if o["role"] == "ENTRY"]
        self.assertEqual(sum(o["qty"] for o in sil_entries), 5)
        self._post("/api/order/action", {"symbol": "SIL", "action": "cancel_all"})

        code, pst_sic = self._post("/api/symbol/exec-target", {"exec_symbol": "SIC"})
        self.assertEqual(code, 200)
        base_sic = round(mid_si / 0.01) * 0.01
        code, br_sic = self._post(
            "/api/order/bracket",
            {
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": round(base_sic + 0.005, 3),
                "stop_price": round(base_sic - 0.095, 3),
                "split_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"SIC bracket failed: {br_sic}")
        self.assertTrue(all(o["symbol"] == "SIC" for o in br_sic["orders"]))
        sic_entries = [o for o in br_sic["orders"] if o["role"] == "ENTRY"]
        sic_stops = [o for o in br_sic["orders"] if o["order_type"] == "STP"]
        ep_sic = float(sic_entries[0]["limit_price"])
        sp_sic = float(sic_stops[0]["stop_price"])
        self.assertAlmostEqual(ep_sic / 0.01, round(ep_sic / 0.01), places=6)
        self.assertAlmostEqual(sp_sic / 0.01, round(sp_sic / 0.01), places=6)
        exp_sic_qty = min(100, max(2, math.floor((250.0 / (abs(ep_sic - sp_sic) * 100.0)) + 1e-9)))
        self.assertEqual(sum(o["qty"] for o in sic_entries), exp_sic_qty)
        self._post("/api/order/action", {"symbol": "SIC", "action": "cancel_all"})

        # 5. Preferred proxy memory: switching back to GC restores 1OZ; switching back to SI restores SIC
        code, back_gc = self._post("/api/symbol/select", {"symbol": "GC"})
        self.assertEqual(code, 200)
        self.assertEqual(back_gc["exec_symbol"], "1OZ")
        code, back_si = self._post("/api/symbol/select", {"symbol": "SI"})
        self.assertEqual(code, 200)
        self.assertEqual(back_si["exec_symbol"], "SIC")

        # Cleanup back to MNQ / MNQ
        self._post("/api/symbol/select", {"symbol": "MNQ"})

    def test_bookmap_watchlists_crud_favorites_and_cross_instance_sync(self):
        import json
        import tempfile
        from pathlib import Path
        from live_charts.watchlist_store import WatchlistStore

        orig_store = serve_bookmap.runtime.watchlist_store
        with tempfile.TemporaryDirectory() as td:
            wl_path = Path(td) / "wl.json"
            sp_path = Path(td) / "stream.json"
            serve_bookmap.runtime.watchlist_store = WatchlistStore(path=wl_path, stream_config_path=sp_path)
            peer_store = WatchlistStore(path=wl_path, stream_config_path=sp_path)
            try:
                # 1. Favorite toggle pin & unpin
                code, fav1 = self._post("/api/watchlists/favorite/toggle", {"symbol": "NVDA"})
                self.assertEqual(code, 200)
                self.assertTrue(fav1["pinned"])
                self.assertIn("NVDA", fav1["named_watchlists"]["Bookmap Favorites"]["symbols"])

                code, fav2 = self._post("/api/watchlists/favorite/toggle", {"symbol": "NVDA"})
                self.assertEqual(code, 200)
                self.assertFalse(fav2["pinned"])
                self.assertNotIn("NVDA", fav2["named_watchlists"]["Bookmap Favorites"]["symbols"])

                # 2. Create custom watchlist & batch-add symbols
                code, cr = self._post("/api/watchlists/create", {"name": "Metals Scalp", "symbols": ["GC", "1OZ"]})
                self.assertEqual(code, 200)
                self.assertEqual(cr["symbols"], ["GC", "1OZ"])

                code, add_r = self._post("/api/watchlists/symbol/add", {"name": "Metals Scalp", "symbol": "SI, SIC, SIL, GC"})
                self.assertEqual(code, 200)
                self.assertEqual(add_r["symbols"], ["GC", "1OZ", "SI", "SIC", "SIL"])

                # 3. GET /api/watchlists includes named_watchlists & favorites_name
                wl_code, wl_raw = self._get("/api/watchlists")
                self.assertEqual(wl_code, 200)
                wl_data = json.loads(wl_raw)
                self.assertEqual(wl_data["favorites_name"], "Bookmap Favorites")
                self.assertEqual(wl_data["named_watchlists"]["Metals Scalp"]["symbols"], ["GC", "1OZ", "SI", "SIC", "SIL"])

                # 4. Cross-instance sync without restart
                peer_lists = peer_store.list_watchlists()
                self.assertIn("Metals Scalp", peer_lists)
                self.assertEqual(peer_lists["Metals Scalp"]["symbols"], ["GC", "1OZ", "SI", "SIC", "SIL"])

                # 5. Remove symbol & delete watchlist
                code, rm_r = self._post("/api/watchlists/symbol/remove", {"name": "Metals Scalp", "symbol": "SIL"})
                self.assertEqual(code, 200)
                self.assertEqual(rm_r["symbols"], ["GC", "1OZ", "SI", "SIC"])

                code, del_r = self._post("/api/watchlists/delete", {"name": "Metals Scalp"})
                self.assertEqual(code, 200)
                self.assertNotIn("Metals Scalp", del_r["named_watchlists"])
                self.assertNotIn("Metals Scalp", peer_store.list_watchlists())
            finally:
                serve_bookmap.runtime.watchlist_store = orig_store

    def test_modify_order_type_transitions_and_rejection(self):
        # Ensure clean MNQ symbol & flat state
        self._post("/api/symbol/select", {"symbol": "MNQ"})
        self._post("/api/order/action", {"symbol": "MNQ", "action": "flatten"})
        self._post("/api/order/action", {"symbol": "MNQ", "action": "cancel_all"})
        code, st = self._post("/api/symbol/select", {"symbol": "MNQ"})
        self.assertEqual(code, 200)
        mid = float(st["backfill"]["columns"][-1]["bbo_bid"])
        lmt_px = round(mid - 2.0, 2)

        code, pl = self._post(
            "/api/order/place",
            {"symbol": "MNQ", "action": "BUY", "order_type": "LMT", "qty": 2, "limit_price": lmt_px, "override_fat_finger": True},
        )
        self.assertEqual(code, 200, f"place LMT failed: {pl}")
        oid = pl["order"]["order_id"]

        # Reject unsupported order type
        import urllib.error
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/api/order/modify", {"order_id": oid, "symbol": "MNQ", "new_order_type": "ICEBERG"})
        self.assertEqual(ctx.exception.code, 400)

        # LMT -> STP
        code, m_stp = self._post("/api/order/modify", {"order_id": oid, "symbol": "MNQ", "new_order_type": "STP"})
        self.assertEqual(code, 200, f"LMT->STP failed: {m_stp}")
        self.assertEqual(m_stp["order"]["order_type"], "STP")
        self.assertIsNone(m_stp["order"]["limit_price"])
        self.assertIsNotNone(m_stp["order"]["stop_price"])

        # STP -> STP LMT
        code, m_sl = self._post("/api/order/modify", {"order_id": oid, "symbol": "MNQ", "new_order_type": "STP LMT"})
        self.assertEqual(code, 200, f"STP->STP LMT failed: {m_sl}")
        self.assertEqual(m_sl["order"]["order_type"], "STP LMT")
        self.assertIsNotNone(m_sl["order"]["limit_price"])
        self.assertIsNotNone(m_sl["order"]["stop_price"])

        # STP LMT -> MKT (fills immediately in SIM)
        code, m_mkt = self._post("/api/order/modify", {"order_id": oid, "symbol": "MNQ", "new_order_type": "MKT"})
        self.assertEqual(code, 200, f"STP LMT->MKT failed: {m_mkt}")
        self.assertEqual(m_mkt["order"]["order_type"], "MKT")
        self.assertEqual(m_mkt["order"]["status"], "Filled")

        # Cleanup flat
        self._post("/api/order/action", {"symbol": "MNQ", "action": "flatten"})
        self._post("/api/order/action", {"symbol": "MNQ", "action": "cancel_all"})

    def test_stop_pts_exact_distance_across_nq_nnq_proxy(self):
        # Chart NQ (0.25 tick), execute NNQ (0.50 tick) -> 40 pts MUST ALWAYS mean 40.00 pts (NOT 80 or 20!)
        self._post("/api/symbol/select", {"symbol": "NQ"})
        self._post("/api/symbol/exec-target", {"exec_symbol": "NNQ"})
        self._post("/api/order/action", {"symbol": "NNQ", "action": "flatten"})
        self._post("/api/order/action", {"symbol": "NNQ", "action": "cancel_all"})

        code, cfg_r = self._post("/api/risk/config", {"default_stop_pts": 40.0})
        self.assertEqual(code, 200)
        self.assertAlmostEqual(cfg_r["risk"]["default_stop_pts"], 40.0)

        code, br = self._post(
            "/api/order/bracket",
            {
                "symbol": "NNQ",
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": 28268.0,
                "stop_price": 0.0,  # Defer to default_stop_pts=40.0
                "split_bracket": True,
                "override_fat_finger": True,
            },
        )
        self.assertEqual(code, 200, f"NNQ stop_pts bracket failed: {br}")
        stops = [o for o in br["orders"] if o["order_type"] == "STP"]
        tps = sorted([o for o in br["orders"] if o["role"].startswith("TP")], key=lambda x: x["limit_price"])
        self.assertTrue(stops and all(abs(o["stop_price"] - 28228.0) < 1e-6 for o in stops))
        self.assertAlmostEqual(tps[0]["limit_price"], 28308.0, places=2)
        self.assertAlmostEqual(tps[1]["limit_price"], 28348.0, places=2)
        self._post("/api/order/action", {"symbol": "NNQ", "action": "cancel_all"})

        # Explicit stop_pts=15.0 on join_bid action overrides default_stop_pts
        code, jb = self._post(
            "/api/order/action",
            {"symbol": "NNQ", "action": "join_bid", "attach_bracket": True, "stop_pts": 15.0, "qty": 2},
        )
        self.assertEqual(code, 200, f"NNQ join_bid stop_pts failed: {jb}")
        jb_entries = [o for o in jb["orders"] if o["role"] == "ENTRY"]
        jb_stops = [o for o in jb["orders"] if o["order_type"] == "STP"]
        self.assertAlmostEqual(jb_entries[0]["limit_price"] - jb_stops[0]["stop_price"], 15.0, places=2)

        # Cleanup & reset default_stop_pts
        self._post("/api/order/action", {"symbol": "NNQ", "action": "cancel_all"})
        self._post("/api/risk/config", {"default_stop_pts": 0.0})
        self._post("/api/symbol/select", {"symbol": "MNQ"})

    def test_zones_api_and_per_symbol_isolation(self):
        import tempfile
        from pathlib import Path
        import serve_bookmap
        from bookmap.zones import ZoneStore

        saved_store = serve_bookmap.runtime.zone_store
        try:
            with tempfile.TemporaryDirectory() as td:
                serve_bookmap.runtime.zone_store = ZoneStore(path=Path(td) / "zones.json")
                # Add custom zone on MNQ
                code, res = self._post(
                    "/api/zones/add",
                    {"symbol": "MNQ", "label": "MNQ Demand", "low": 21440.0, "high": 21445.0, "color": "#22c55e"},
                )
                self.assertEqual(code, 200)
                self.assertTrue(res["ok"])
                self.assertEqual(res["zone"]["label"], "MNQ Demand")

                # Update auto-zone settings on NVDA only
                code, sres = self._post(
                    "/api/zones/settings",
                    {"symbol": "NVDA", "show_daily_mas": True, "show_hourly_mas": False, "show_drendel_gaps": True, "zone_tol_ticks": 6},
                )
                self.assertEqual(code, 200)
                self.assertFalse(sres["settings"]["show_hourly_mas"])
                self.assertEqual(sres["settings"]["zone_tol_ticks"], 6)

                # Confirm MNQ zone does NOT leak to NVDA
                code, nv_raw = self._get("/api/zones?symbol=NVDA")
                self.assertEqual(code, 200)
                nv_z = json.loads(nv_raw)
                self.assertNotIn("MNQ Demand", [z["label"] for z in nv_z["zones"]])

                # Remove custom zone on MNQ
                zid = res["zone"]["id"]
                code, rm = self._post("/api/zones/remove", {"symbol": "MNQ", "id": zid})
                self.assertEqual(code, 200)
                self.assertTrue(rm["ok"])
                self.assertNotIn(zid, [z["id"] for z in rm["zones"]])
        finally:
            serve_bookmap.runtime.zone_store = saved_store

    def test_zone_alerts_endpoints_and_recorder_meta(self):
        import tempfile
        from collections import deque
        from pathlib import Path
        from bookmap.protocol import DetectorEvent

        code, raw = self._get("/api/state")
        self.assertEqual(code, 200)
        st = json.loads(raw)
        self.assertIn("zone_alerts", st)
        self.assertIsInstance(st["zone_alerts"], list)

        sym = st["symbol"]
        # Seed a zone alert on runtime tracker and verify GET + clear endpoints
        fake_ev = DetectorEvent(
            id="za_test_1",
            ts_ns=time.time_ns(),
            symbol=sym,
            event_type="ZONE_ENTRY",
            price=21500.0,
            score=75,
            bias="neutral",
            level_context="Test Level",
            summary="Entered zone Test Level",
        )
        serve_bookmap.runtime.zone_tracker.alert_history.setdefault(sym, deque(maxlen=200)).append(fake_ev)

        code, raw = self._get(f"/api/zones/alerts?symbol={sym}")
        self.assertEqual(code, 200)
        payload = json.loads(raw)
        self.assertTrue(payload["ok"])
        self.assertTrue(any(a["id"] == "za_test_1" for a in payload["zone_alerts"]))

        code, cleared = self._post("/api/zones/alerts/clear", {"symbol": sym})
        self.assertEqual(code, 200)
        self.assertTrue(cleared["ok"])
        self.assertEqual(cleared["zone_alerts"], [])

        # Verify record_start writes metadata sidecar cleanly in isolated temp dir
        orig_out = serve_bookmap.runtime.recorder.out_dir
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                serve_bookmap.runtime.recorder.out_dir = Path(tmpdir)
                code, r1 = self._post("/api/replay/control", {"action": "record_start"})
                self.assertEqual(code, 200)
                self.assertTrue(r1["health"]["recorder"]["enabled"])
                tag = r1["health"]["recorder"]["session_tag"]
                meta_p = Path(tmpdir) / f"{tag}_meta.json"
                self.assertTrue(meta_p.exists())
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                self.assertIn("zones_by_symbol", meta)
                self.assertIn("levels_by_symbol", meta)
                code, r2 = self._post("/api/replay/control", {"action": "record_stop"})
                self.assertEqual(code, 200)
                self.assertFalse(r2["health"]["recorder"]["enabled"])
        finally:
            serve_bookmap.runtime.recorder.stop()
            serve_bookmap.runtime.recorder.out_dir = orig_out

    def test_scale_pct_and_cross_client_open_orders(self):
        import urllib.error
        from types import SimpleNamespace
        from bookmap.config import IBKRConfig, RiskConfig
        from bookmap.ib_exec_client import IBExecClient

        # 1. Bookmap scale_25 / scale_pct / scale_75 + exit trimming
        code, st_raw = self._post("/api/symbol/select", {"symbol": "MNQ"})
        self.assertEqual(code, 200)
        mid = st_raw["backfill"]["columns"][-1]["bbo_bid"]
        self._post("/api/order/action", {"symbol": "MNQ", "action": "flatten"})
        code, br = self._post(
            "/api/order/bracket",
            {
                "symbol": "MNQ",
                "action": "BUY",
                "qty": 5,
                "entry_type": "MKT",
                "stop_price": round(mid - 10.0, 2),
                "tp1_price": round(mid + 10.0, 2),
                "tp2_price": round(mid + 20.0, 2),
                "split_bracket": True,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(br["ok"])

        with self.assertRaises(urllib.error.HTTPError) as ctx_err:
            self._post("/api/order/action", {"symbol": "MNQ", "action": "scale_pct", "pct": 0})
        self.assertEqual(ctx_err.exception.code, 400)

        code, sc40 = self._post("/api/order/action", {"symbol": "MNQ", "action": "scale_pct", "pct": 40})
        self.assertEqual(code, 200)
        self.assertEqual(sc40["qty"], 2)
        self.assertEqual(sc40["remaining_qty"], 3)

        code, sync_res = self._post("/api/orders/sync", {})
        self.assertEqual(code, 200)
        sl_qty = sum(o["qty"] for o in sync_res["orders"] if o["symbol"] == "MNQ" and o["order_type"] in ("STP", "STP LMT"))
        tp_qty = sum(o["qty"] for o in sync_res["orders"] if o["symbol"] == "MNQ" and o["order_type"] == "LMT" and o["parent_id"] != 0)
        self.assertLessEqual(sl_qty, 3)
        self.assertLessEqual(tp_qty, 3)

        code, sc25 = self._post("/api/order/action", {"symbol": "MNQ", "action": "scale_25"})
        self.assertEqual(code, 200)
        self.assertEqual(sc25["qty"], 1)
        self.assertEqual(sc25["remaining_qty"], 2)

        code, sc75 = self._post("/api/order/action", {"symbol": "MNQ", "action": "scale_75"})
        self.assertEqual(code, 200)
        self.assertEqual(sc75["qty"], 2)
        self.assertEqual(sc75["remaining_qty"], 0)
        self._post("/api/order/action", {"symbol": "MNQ", "action": "flatten"})

        # 2. IBExecClient.sync_open_orders calls reqAllOpenOrdersAsync & infers cross-client SL/TP roles
        client = IBExecClient(IBKRConfig(), RiskConfig())
        called = {"all_open": 0}
        fake_sl = SimpleNamespace(
            contract=SimpleNamespace(symbol="NNQ"),
            order=SimpleNamespace(orderId=0, permId=99001, parentId=0, clientId=301, action="SELL", orderType="STP", totalQuantity=2, auxPrice=28240.0, lmtPrice=0.0, tif="GTC", ocaGroup="", algoStrategy="Off", transmit=True),
            orderStatus=SimpleNamespace(status="Submitted", filled=0, avgFillPrice=0.0),
        )
        fake_tp = SimpleNamespace(
            contract=SimpleNamespace(symbol="NNQ"),
            order=SimpleNamespace(orderId=45, permId=99002, parentId=44, clientId=301, action="SELL", orderType="LMT", totalQuantity=2, auxPrice=0.0, lmtPrice=28320.0, tif="GTC", ocaGroup="", algoStrategy="Off", transmit=True),
            orderStatus=SimpleNamespace(status="PreSubmitted", filled=0, avgFillPrice=0.0),
        )

        async def _req_all():
            called["all_open"] += 1
            return [fake_sl, fake_tp]

        client.connected = True
        client.ib = SimpleNamespace(
            reqAllOpenOrdersAsync=_req_all,
            openTrades=lambda: [fake_sl, fake_tp],
            positions=lambda: [SimpleNamespace(contract=SimpleNamespace(symbol="NNQ"), position=2)],
        )
        orders = asyncio.run(client.sync_open_orders("NNQ"))
        self.assertEqual(called["all_open"], 1)
        self.assertEqual(len(orders), 2)
        by_id = {o.order_id: o for o in orders}
        self.assertEqual(by_id[99001].client_id, 301)
        self.assertEqual(by_id[99001].role, "SL")
        self.assertEqual(by_id[45].client_id, 301)
        self.assertEqual(by_id[45].role, "TP")

    def test_bracket_rejects_over_budget_risk_sizing(self):
        import urllib.error

        orig_risk = (
            serve_bookmap.runtime.risk_cfg.sizing_mode,
            serve_bookmap.runtime.risk_cfg.default_risk_dollars,
            serve_bookmap.runtime.risk_cfg.split_bracket,
        )
        try:
            self._post(
                "/api/risk/config",
                {"sizing_mode": "risk", "default_risk_dollars": 10.0, "split_bracket": True},
            )
            data = json.dumps({
                "symbol": "MNQ",
                "action": "BUY",
                "entry_type": "LMT",
                "entry_price": 28236.0,
                "stop_price": 28211.0,  # 25 pts * $2/pt = $50/ct > $10 budget
                "tp1_price": 28261.0,
                "tp2_price": 28286.0,
                "split_bracket": True,
                "override_fat_finger": True,
            }).encode("utf-8")
            req = urllib.request.Request(
                f"{self.base}/api/order/bracket",
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 400)
            body = json.loads(ctx.exception.read().decode("utf-8"))
            self.assertFalse(body["ok"])
            self.assertIn("$50.00/ct", body["error"])
            self.assertIn("smaller contract", body["error"])
        finally:
            self._post(
                "/api/risk/config",
                {
                    "sizing_mode": orig_risk[0],
                    "default_risk_dollars": orig_risk[1],
                    "split_bracket": orig_risk[2],
                },
            )

    def test_sync_open_orders_prunes_stale_cross_client_ghosts(self):
        from types import SimpleNamespace
        from bookmap.config import IBKRConfig, RiskConfig
        from bookmap.ib_exec_client import IBExecClient

        emitted = []
        client = IBExecClient(
            IBKRConfig(exec_client_id=321),
            RiskConfig(),
            on_order_event=lambda o: emitted.append(o),
        )

        def _mk(oid, perm, parent, cid, otype, action, status, lmt=0.0, aux=0.0, filled=0):
            return SimpleNamespace(
                contract=SimpleNamespace(symbol="MNQ"),
                order=SimpleNamespace(
                    orderId=oid, permId=perm, parentId=parent, clientId=cid,
                    action=action, orderType=otype, totalQuantity=1,
                    auxPrice=aux, lmtPrice=lmt, tif="GTC", ocaGroup="",
                    algoStrategy="Off", transmit=True,
                ),
                orderStatus=SimpleNamespace(status=status, filled=filled, avgFillPrice=0.0),
            )

        t13 = _mk(13, 1013, 0, 301, "LMT", "BUY", "Submitted", lmt=28218.0)
        t14 = _mk(14, 1014, 13, 301, "LMT", "SELL", "Submitted", lmt=28228.0)
        t15 = _mk(15, 1015, 13, 301, "STP", "SELL", "PreSubmitted", aux=28208.0)
        t16 = _mk(16, 1016, 0, 301, "LMT", "BUY", "Submitted", lmt=28218.0)
        t17 = _mk(17, 1017, 16, 301, "LMT", "SELL", "Submitted", lmt=28308.0)
        t18 = _mk(18, 1018, 16, 301, "STP", "SELL", "PreSubmitted", aux=28218.25)
        all_cached = [t13, t14, t15, t16, t17, t18]
        live_now = [t17, t18]

        async def _req_all():
            return list(live_now)

        client.connected = True
        client.ib = SimpleNamespace(
            reqAllOpenOrdersAsync=_req_all,
            openTrades=lambda: [
                t for t in all_cached
                if t.orderStatus.status not in ("Cancelled", "Filled", "Inactive", "ApiCancelled")
            ],
            positions=lambda: [SimpleNamespace(contract=SimpleNamespace(symbol="MNQ"), position=1)],
        )

        orders = asyncio.run(client.sync_open_orders("MNQ"))
        self.assertEqual([o.order_id for o in orders], [17, 18])
        for ghost in (t13, t14, t15, t16):
            self.assertEqual(ghost.orderStatus.status, "Cancelled")
        cancelled_ids = {o.order_id for o in emitted if o.status == "Cancelled"}
        self.assertEqual(cancelled_ids, {13, 14, 15, 16})

    def test_cross_client_modify_and_cancel_proxy_to_peer(self):
        from http.server import BaseHTTPRequestHandler, HTTPServer
        from types import SimpleNamespace
        from bookmap.config import IBKRConfig, RiskConfig
        from bookmap.ib_exec_client import IBExecClient
        from bookmap.protocol import OrderModifyRequest

        received = []

        class _PeerHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received.append((self.path, body))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                if self.path == "/api/order/modify-batch":
                    m = body["modifications"][0]
                    resp = {
                        "ok": True,
                        "orders": [{
                            "order_id": m["order_id"],
                            "parent_id": 16,
                            "symbol": "MNQ",
                            "action": "SELL",
                            "order_type": "LMT",
                            "qty": 1,
                            "filled_qty": 0,
                            "limit_price": m["new_price"],
                            "stop_price": None,
                            "avg_fill_price": 0.0,
                            "status": "Submitted",
                            "tif": "GTC",
                            "oca_group": "",
                            "role": "TP2",
                            "adaptive": "Off",
                            "transmit": True,
                            "broker": "IBKR",
                            "client_id": 301,
                            "updated_ts_ns": time.time_ns(),
                        }],
                    }
                else:
                    resp = {"ok": True, "message": "cancel_sent"}
                self.wfile.write(json.dumps(resp).encode("utf-8"))

            def log_message(self, format, *args):
                return

        peer_srv = HTTPServer(("127.0.0.1", 0), _PeerHandler)
        peer_port = peer_srv.server_address[1]
        peer_thr = threading.Thread(target=peer_srv.serve_forever, daemon=True)
        peer_thr.start()
        try:
            client = IBExecClient(IBKRConfig(exec_client_id=321), RiskConfig())
            client.peer_exec_urls = {301: f"http://127.0.0.1:{peer_port}"}

            t17 = SimpleNamespace(
                contract=SimpleNamespace(symbol="MNQ"),
                order=SimpleNamespace(
                    orderId=17, permId=1017, parentId=16, clientId=301,
                    action="SELL", orderType="LMT", totalQuantity=1,
                    auxPrice=0.0, lmtPrice=28308.0, tif="GTC", ocaGroup="",
                    algoStrategy="Off", transmit=True,
                ),
                orderStatus=SimpleNamespace(status="Submitted", filled=0, avgFillPrice=0.0),
            )
            t_manual = SimpleNamespace(
                contract=SimpleNamespace(symbol="MNQ"),
                order=SimpleNamespace(
                    orderId=0, permId=5555, parentId=0, clientId=0,
                    action="SELL", orderType="LMT", totalQuantity=1,
                    auxPrice=0.0, lmtPrice=28350.0, tif="GTC", ocaGroup="",
                    algoStrategy="Off", transmit=True,
                ),
                orderStatus=SimpleNamespace(status="Submitted", filled=0, avgFillPrice=0.0),
            )
            ib_calls = {"place": 0, "cancel": 0}

            async def _req_all():
                return [t17, t_manual]

            client.connected = True
            client.ib = SimpleNamespace(
                reqAllOpenOrdersAsync=_req_all,
                openTrades=lambda: [t17, t_manual],
                positions=lambda: [SimpleNamespace(contract=SimpleNamespace(symbol="MNQ"), position=1)],
                placeOrder=lambda *a, **k: ib_calls.__setitem__("place", ib_calls["place"] + 1),
                cancelOrder=lambda *a, **k: ib_calls.__setitem__("cancel", ib_calls["cancel"] + 1),
            )

            # 1. Modify TP2 (clientId=301) from clientId=321 -> proxies to peer 301, never calls ib.placeOrder
            ok_m, msg_m, mod_o = asyncio.run(
                client.modify_order(OrderModifyRequest(order_id=17, symbol="MNQ", new_price=28320.0, client_id=301))
            )
            self.assertTrue(ok_m, msg_m)
            self.assertEqual(msg_m, "proxied_to_client_301")
            self.assertEqual(ib_calls["place"], 0)
            self.assertEqual(received[0][0], "/api/order/modify-batch")
            self.assertEqual(received[0][1]["modifications"][0]["order_id"], 17)
            self.assertEqual(received[0][1]["modifications"][0]["new_price"], 28320.0)
            self.assertIsNotNone(mod_o)

            # 2. Cancel TP2 (clientId=301) from clientId=321 -> proxies to peer 301, never calls ib.cancelOrder
            ok_c, msg_c = asyncio.run(client.cancel_order(17, client_id=301))
            self.assertTrue(ok_c, msg_c)
            self.assertEqual(msg_c, "cancel_proxied_to_client_301")
            self.assertEqual(ib_calls["cancel"], 0)
            self.assertEqual(received[1][0], "/api/order/cancel")
            self.assertEqual(received[1][1], {"order_id": 17, "client_id": 301})

            # 3. Manual TWS order (clientId=0) -> clear error, never sends ib.placeOrder (no Error 135!)
            ok_t, msg_t, _ = asyncio.run(
                client.modify_order(OrderModifyRequest(order_id=5555, symbol="MNQ", new_price=28360.0, client_id=0))
            )
            self.assertFalse(ok_t)
            self.assertIn("clientId=0", msg_t)
            self.assertEqual(ib_calls["place"], 0)
        finally:
            peer_srv.shutdown()
            peer_srv.server_close()

    def test_multi_tab_ws_independent_symbols_and_recording_isolation(self):
        import tempfile
        from pathlib import Path

        orig_out_dir = serve_bookmap.runtime.recorder.out_dir
        with tempfile.TemporaryDirectory() as td:
            serve_bookmap.runtime.recorder.out_dir = Path(td)
            try:
                # 1. Start recording pinned to NQ on tabA
                code, rec_start = self._post(
                    "/api/replay/control",
                    {"action": "record_start", "symbol": "NQ", "tab_id": "tabA"},
                )
                self.assertEqual(code, 200)
                self.assertEqual(rec_start["health"]["recorder"]["recorded_symbols"], ["NQ"])
                self.assertEqual(rec_start["health"]["recorder"]["pinned_symbols"], ["NQ"])

                async def _check_multi():
                    uri_a = f"ws://127.0.0.1:{self.port}/ws/stream?tab_id=tabA&symbol=NQ"
                    uri_b = f"ws://127.0.0.1:{self.port}/ws/stream?tab_id=tabB&symbol=ES"
                    async with websockets.connect(uri_a) as wsa, websockets.connect(uri_b) as wsb:
                        init_a = json.loads(await asyncio.wait_for(wsa.recv(), timeout=5))
                        init_b = json.loads(await asyncio.wait_for(wsb.recv(), timeout=5))
                        self.assertEqual(init_a["type"], "init_state")
                        self.assertEqual(init_a["state"]["symbol"], "NQ")
                        self.assertEqual(init_b["type"], "init_state")
                        self.assertEqual(init_b["state"]["symbol"], "ES")

                        # Switch tabB to NVDA via REST; tabA must stay on NQ
                        loop = asyncio.get_running_loop()
                        st_b = await loop.run_in_executor(
                            None,
                            lambda: self._post("/api/symbol/select", {"symbol": "NVDA", "tab_id": "tabB"})[1],
                        )
                        self.assertEqual(st_b["symbol"], "NVDA")

                        # Drain any queued pre-switch frames briefly, then confirm strict isolation
                        seen_a = set()
                        seen_b = set()
                        deadline = time.time() + 4.0
                        while time.time() < deadline and (not ("NQ" in seen_a and "NVDA" in seen_b)):
                            for ws, target_set, label in ((wsa, seen_a, "A"), (wsb, seen_b, "B")):
                                try:
                                    raw = await asyncio.wait_for(ws.recv(), timeout=0.25)
                                except asyncio.TimeoutError:
                                    continue
                                msg = json.loads(raw)
                                if msg.get("type") == "market_frame":
                                    if label == "A":
                                        self.assertEqual(msg["symbol"], "NQ")
                                    else:
                                        self.assertIn(msg["symbol"], ("ES", "NVDA"))
                                    target_set.add(msg["symbol"])

                        self.assertIn("NQ", seen_a)
                        self.assertIn("NVDA", seen_b)
                        # Confirm NQ remains tracked for background recording while tabB switched away
                        self.assertIn("NQ", serve_bookmap.runtime.tracked_symbols())

                        # Defense-in-depth: a duplicate tab_id connecting while tabA is open must NOT
                        # get hijacked when tabA switches symbols (or hijack tabA).
                        async with websockets.connect(f"ws://127.0.0.1:{self.port}/ws/stream?tab_id=tabA") as wsa_dup:
                            init_dup = json.loads(await asyncio.wait_for(wsa_dup.recv(), timeout=5))
                            self.assertEqual(init_dup["type"], "init_state")
                            self.assertEqual(init_dup["state"]["symbol"], "NQ")
                            dup_entries = [
                                info for ws_obj, info in serve_bookmap.runtime.ws_clients.items()
                                if info.get("tab_id", "").startswith("tabA")
                            ]
                            self.assertEqual(len(dup_entries), 2)
                            self.assertEqual(len({e["tab_id"] for e in dup_entries}), 2)
                            # Switch original tabA -> ES; wsa_dup must stay isolated on NQ
                            st_a2 = await loop.run_in_executor(
                                None,
                                lambda: self._post("/api/symbol/select", {"symbol": "ES", "tab_id": "tabA"})[1],
                            )
                            self.assertEqual(st_a2["symbol"], "ES")
                            dup_infos = [
                                info["symbol"] for info in serve_bookmap.runtime.ws_clients.values()
                                if info.get("tab_id", "").startswith("tabA")
                            ]
                            self.assertEqual(sorted(dup_infos), ["ES", "NQ"])

                asyncio.run(_check_multi())

                # Verify tabA health & recorded parquet exist for NQ with actual rows
                code, rec_stop = self._post("/api/replay/control", {"action": "record_stop"})
                self.assertEqual(code, 200)
                self.assertEqual(rec_stop["health"]["recorder"]["recorded_symbols"], [])
                self.assertEqual(rec_stop["health"]["recorder"]["pinned_symbols"], [])
                self.assertGreater(rec_stop["health"]["recorder"]["l2_written"], 0)
                nq_files = list(Path(td).glob("NQ_*_l2.parquet"))
                self.assertEqual(len(nq_files), 1)
                import pyarrow.parquet as pq
                self.assertGreater(pq.read_table(nq_files[0]).num_rows, 0)
                # Clean up test tab views
                serve_bookmap.runtime.tab_views.pop("tabA", None)
                serve_bookmap.runtime.tab_views.pop("tabB", None)
                self._post("/api/symbol/select", {"symbol": "MNQ"})
            finally:
                serve_bookmap.runtime.recorder.stop()
                serve_bookmap.runtime.recorded_symbols = []
                serve_bookmap.runtime.ib_data.slots.set_pinned([])
                serve_bookmap.runtime.recorder.out_dir = orig_out_dir


class TestBookmapZonesAndDepth(unittest.TestCase):
    def test_equity_depth_rows_and_futures_cap(self):
        from bookmap.config import resolve_instrument
        from bookmap.replay_engine import SyntheticFeedGenerator

        eq = resolve_instrument("NVDA", equity_depth_rows=45)
        self.assertEqual(eq.num_rows, 45)
        eq_cap = resolve_instrument("NVDA", equity_depth_rows=200)
        self.assertEqual(eq_cap.num_rows, 50)
        fut = resolve_instrument("MNQ", equity_depth_rows=50)
        self.assertEqual(fut.num_rows, 10)  # CME futures capped at 10

        gen = SyntheticFeedGenerator(eq, seed=7, depth_rows=35)
        bids, asks, _ = gen.next_step()
        self.assertEqual(len(bids), 35)
        self.assertEqual(len(asks), 35)

    def test_zone_store_auto_zones_and_reaction_tracker(self):
        import tempfile
        import time
        from pathlib import Path
        from bookmap.book_state import OrderBookState
        from bookmap.config import resolve_instrument
        from bookmap.detectors import MicrostructureEngine
        from bookmap.protocol import BookLevel, DetectorEvent
        from bookmap.zones import ZoneReactionTracker, ZoneStore, build_auto_zones

        with tempfile.TemporaryDirectory() as td:
            zs = ZoneStore(path=Path(td) / "z.json")
            z = zs.add_zone("MNQ", "Test Support", low=21450.0, high=21452.0, min_tick=0.25)
            self.assertEqual(z["kind"], "custom")
            self.assertEqual(zs.get_custom_zones("NVDA"), [])
            zs2 = ZoneStore(path=Path(td) / "z.json")
            self.assertEqual(len(zs2.get_custom_zones("MNQ")), 1)

        # Auto zones with synthetic 1H bars + real NVDA daily data
        eq_spec = resolve_instrument("NVDA")
        bars_1h = [{"time": 1790000000 + i * 3600, "open": 135.0, "high": 136.0, "low": 134.0, "close": 135.0 + i * 0.1, "volume": 1000.0} for i in range(60)]
        az = build_auto_zones("NVDA", eq_spec, {"show_daily_mas": True, "show_hourly_mas": True, "show_drendel_gaps": True, "zone_tol_ticks": 4}, bars_1h=bars_1h, ref_price=140.0)
        kinds = {a["kind"] for a in az}
        self.assertIn("hourly_ma", kinds)

        # Reaction tracker detects DEFENDED (BULL) & MicrostructureEngine tags zone label
        mnq = resolve_instrument("MNQ")
        book = OrderBookState(mnq)
        book.zones = [z]
        now_ns = time.time_ns()
        book.apply_l2_snapshot(
            bids=[BookLevel(21450.5, 120.0), BookLevel(21450.25, 80.0)],
            asks=[BookLevel(21451.0, 20.0)],
            ts_ns=now_ns,
        )
        book.apply_trade(21450.5, 30.0, ts_ns=now_ns, side="sell")
        det = MicrostructureEngine()
        self.assertEqual(det._level_context(book, 21450.75), "Test Support")

        tr = ZoneReactionTracker(cooldown_sec=20.0)
        tr.record_trade("MNQ", 21450.5, "sell", 30.0, now_ns)
        ev_abs = DetectorEvent(id="e1", ts_ns=now_ns, symbol="MNQ", event_type="ABSORPTION", price=21450.5, score=85, bias="bull", level_context="Test Support", summary="Bid absorb")
        reactions, emitted = tr.evaluate(book, book.zones, {"ofi_z": 1.8}, [ev_abs], now_ns)
        self.assertEqual(len(reactions), 1)
        self.assertEqual(reactions[0]["status"], "INSIDE")
        self.assertEqual(reactions[0]["verdict"], "DEFENDED (BULL)")
        self.assertEqual([e.event_type for e in emitted], ["ZONE_ENTRY", "ZONE_REACTION"])

        # Cooldown suppresses duplicate alert within 20s (and hysteresis suppresses repeat ZONE_ENTRY)
        _, emitted2 = tr.evaluate(book, book.zones, {"ofi_z": 1.8}, [ev_abs], now_ns + 5_000_000_000)
        self.assertEqual(emitted2, [])

    def test_no_hist_footprint_pollution_no_phantom_imb_and_futures_daily_zones(self):
        import time
        from bookmap.book_state import OrderBookState
        from bookmap.config import resolve_instrument
        from bookmap.detectors import MicrostructureEngine
        from bookmap.zones import build_auto_zones

        nq = resolve_instrument("NQ")
        book = OrderBookState(nq)
        now_ns = time.time_ns()

        # 1. Historical backfill trades (`ibkr_hist`) MUST NOT pollute rolling footprint
        for i in range(5):
            book.apply_trade(28263.25 + i * 0.25, 40.0, ts_ns=now_ns, side="buy", source="ibkr_hist")
        self.assertEqual(book.get_rolling_footprint(now_ns=now_ns, window_sec=20.0), {})

        # 2. Live stacked imbalance requires strictly consecutive ticks AND proximity to current trade
        det = MicrostructureEngine(cooldown_sec=0.0)
        base_tk = int(round(28260.0 / 0.25))
        # Seed 3 non-consecutive ticks -> MUST NOT trigger
        for off in (0, 2, 4):
            book.apply_trade((base_tk + off) * 0.25, 30.0, ts_ns=now_ns, side="buy", source="ibkr")
        ev_gap = det._detect_stacked_imbalance(book, now_ns, focus_tk=base_tk + 4)
        self.assertIsNone(ev_gap)

        # Seed 3 strictly consecutive ticks at 28263.00..28263.50
        book.reset_session()
        for off in (12, 13, 14):
            book.apply_trade((base_tk + off) * 0.25, 30.0, ts_ns=now_ns, side="buy", source="ibkr")
        # Trade far away (off=0, 12 ticks below) MUST NOT emit phantom IMB at 28263.50!
        self.assertIsNone(det._detect_stacked_imbalance(book, now_ns, focus_tk=base_tk))
        # Trade right at the imbalance (off=14) MUST emit IMB right there
        ev_ok = det._detect_stacked_imbalance(book, now_ns, focus_tk=base_tk + 14)
        self.assertIsNotNone(ev_ok)
        self.assertEqual(ev_ok.event_type, "IMBALANCE")
        self.assertAlmostEqual(ev_ok.price, (base_tk + 14) * 0.25, places=2)

        # 3. Futures auto-zones load Daily MAs (10/21/50/200) & Drendel Gaps when `bars_1d` is supplied
        bars_1d = []
        base_t = 1770000000
        for i in range(220):
            px = 26000.0 + i * 10.0
            if i == 200:
                px += 150.0  # Create an unmistakable gap up for Drendel Gap detection
            bars_1d.append({
                "time": base_t + i * 86400,
                "open": px,
                "high": px + 60.0,
                "low": px - 30.0,
                "close": px + 40.0,
                "volume": 10000.0,
            })
        az = build_auto_zones(
            "NQ",
            nq,
            {"show_daily_mas": True, "show_hourly_mas": False, "show_intraday_mas": False, "show_drendel_gaps": True, "zone_tol_ticks": 4},
            bars_1d=bars_1d,
            ref_price=28250.0,
        )
        labels = {z["label"] for z in az}
        self.assertTrue({"D1 EMA10", "D1 EMA20", "D1 SMA50", "D1 SMA200"}.issubset(labels))
        self.assertTrue(any(z["kind"] == "drendel_gap" for z in az))

    def test_slot_manager_pin_prevents_eviction(self):
        from bookmap.ib_data_client import SubscriptionSlotManager

        mgr = SubscriptionSlotManager(max_depth_slots=3, max_tbt_slots=5, cooldown_sec=15.0)
        mgr.acquire("NQ", now=0.0)
        mgr.acquire("META", now=1.0)
        mgr.acquire("AMZN", now=2.0)
        mgr.pin("NQ")
        self.assertEqual(mgr.pinned_symbols(), ["NQ"])
        self.assertEqual(mgr.status()["pinned_symbols"], ["NQ"])

        # Acquiring ES must skip pinned NQ and evict oldest unpinned (META)
        ok_new, evicted, status = mgr.acquire("ES", now=3.0)
        self.assertTrue(ok_new)
        self.assertEqual(evicted, ["META"])
        self.assertEqual(status, "subscribed")
        self.assertTrue(mgr.is_warm("NQ"))
        self.assertTrue(mgr.is_warm("ES"))

        # Pin all remaining slots -> new symbol must fail cleanly without evicting any
        mgr.pin("AMZN")
        mgr.pin("ES")
        ok_new2, evicted2, status2 = mgr.acquire("NVDA", now=4.0)
        self.assertFalse(ok_new2)
        self.assertEqual(evicted2, [])
        self.assertEqual(status2, "all_slots_pinned")
        self.assertFalse(mgr.is_warm("NVDA"))
        self.assertEqual(set(mgr.status()["warm_symbols"]), {"NQ", "AMZN", "ES"})

        # Unpinning restores normal LRU eviction
        mgr.unpin("AMZN")
        ok_new3, evicted3, status3 = mgr.acquire("NVDA", now=5.0)
        self.assertTrue(ok_new3)
        self.assertEqual(evicted3, ["AMZN"])
        self.assertEqual(status3, "subscribed")

    def test_default_tws_live_config_and_auto_connect_fallback_and_safety_lock(self):
        from bookmap.config import IBKRConfig
        from unittest.mock import AsyncMock, patch

        cfg = IBKRConfig()
        self.assertEqual(cfg.target, "tws_live")
        self.assertEqual(cfg.resolve_port(), 7496)

        rt = serve_bookmap.runtime
        orig_mode = rt.app_mode
        orig_target = rt.ibkr_cfg.target
        orig_port = rt.ibkr_cfg.port
        orig_armed = rt.risk_cfg.live_armed
        try:
            rt.risk_cfg.live_armed = True
            with patch.object(rt.ib_data, "connect", new=AsyncMock(return_value=(False, "refused"))), \
                 patch.object(rt.ib_exec, "connect", new=AsyncMock(return_value=(False, "refused"))):
                asyncio.run(serve_bookmap._auto_connect_tws_live())
            self.assertEqual(rt.app_mode, "replay")
            self.assertFalse(rt.risk_cfg.live_armed)

            rt.risk_cfg.live_armed = True
            with patch.object(rt.ib_data, "connect", new=AsyncMock(return_value=(True, "ok"))), \
                 patch.object(rt.ib_exec, "connect", new=AsyncMock(return_value=(True, "ok"))), \
                 patch.object(serve_bookmap, "_hydrate_book_from_ibkr", new=AsyncMock(return_value=(True, "ok"))):
                asyncio.run(serve_bookmap._auto_connect_tws_live())
            self.assertEqual(rt.app_mode, "ibkr")
            self.assertEqual(rt.ibkr_cfg.target, "tws_live")
            self.assertEqual(rt.ibkr_cfg.resolve_port(), 7496)
            self.assertFalse(rt.risk_cfg.live_armed)
        finally:
            rt.app_mode = orig_mode
            rt.ibkr_cfg.target = orig_target
            rt.ibkr_cfg.port = orig_port
            rt.risk_cfg.live_armed = orig_armed


if __name__ == "__main__":
    unittest.main()
