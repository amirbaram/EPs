"""Offline tests for PreTradeRiskGuard, atomic IBKR bracket builders & SimExecutionEngine."""

import unittest

from bookmap.config import RiskConfig, compute_risk_qty, resolve_instrument
from bookmap.ib_exec_client import build_bracket_order_specs, build_single_order_spec, build_split_bracket_order_specs
from bookmap.protocol import BracketRequest, OrderModifyRequest
from bookmap.replay_engine import PreTradeRiskGuard, SimExecutionEngine


class TestBookmapExecutionGuards(unittest.TestCase):
    def test_risk_qty_calculation(self):
        # MNQ multiplier=2.0, stop distance=5 pts => $10/contract => $250 risk => 25 capped by max_qty
        self.assertEqual(compute_risk_qty(250.0, 21450.0, 21445.0, multiplier=2.0, max_qty=20), 20)
        self.assertEqual(compute_risk_qty(250.0, 21450.0, 21437.5, multiplier=2.0, max_qty=20), 10)
        # Equity multiplier=1.0, stop distance=2.50 => 100 shares
        self.assertEqual(compute_risk_qty(250.0, 140.0, 137.5, multiplier=1.0, max_qty=1000), 100)

    def test_paper_vs_live_gate(self):
        risk = RiskConfig(live_armed=False)
        guard = PreTradeRiskGuard(risk)
        ok, _ = guard.check_connection_gate(is_live=True, account_id="U1234567")
        self.assertFalse(ok)
        ok, _ = guard.check_connection_gate(is_live=False, account_id="DU1234567")
        self.assertTrue(ok)
        ok, _ = guard.check_connection_gate(is_live=False, account_id="U1234567")
        self.assertFalse(ok)
        risk.live_armed = True
        ok, _ = guard.check_connection_gate(is_live=True, account_id="DU1234567")
        self.assertFalse(ok)
        ok, _ = guard.check_connection_gate(is_live=True, account_id="U1234567")
        self.assertTrue(ok)

    def test_atomic_bracket_transmit_flags(self):
        spec = resolve_instrument("MNQ")
        req = BracketRequest(
            symbol="MNQ",
            action="BUY",
            qty=2,
            entry_type="LMT",
            entry_price=21450.13,  # quantizes to 21450.25
            stop_price=21447.08,   # quantizes to 21447.00
            tp1_price=21453.30,    # quantizes to 21453.25
            tp2_price=21456.60,    # quantizes to 21456.50
            split_bracket=True,
            adaptive="Urgent",
        )
        single = build_bracket_order_specs(spec, req, 10, 11, 12, "OCA_1")
        self.assertEqual([o["transmit"] for o in single], [False, False, True])
        self.assertEqual(single[0]["lmtPrice"], 21450.25)
        # Adaptive must NOT be attached to direct-routed CME futures, and outsideRth=False avoids Warning 2109
        self.assertNotIn("algoStrategy", single[0])
        self.assertFalse(single[0]["outsideRth"])
        # Bracket children omit manual ocaGroup so TWS allows in-place SL/TP drag-modify (no Error 10326/10327)
        self.assertEqual(single[1]["ocaGroup"], "")
        self.assertEqual(single[2]["ocaGroup"], "")
        self.assertEqual(single[2]["auxPrice"], 21447.00)

        # Adaptive IS attached to SMART-routed US equities
        eq_spec = resolve_instrument("NVDA")
        eq_req = BracketRequest(
            symbol="NVDA",
            action="BUY",
            qty=10,
            entry_type="LMT",
            entry_price=138.50,
            stop_price=137.50,
            tp1_price=139.50,
            adaptive="Urgent",
        )
        eq_single = build_bracket_order_specs(eq_spec, eq_req, 20, 21, 22, "OCA_2")
        self.assertEqual(eq_single[0]["algoStrategy"], "Adaptive")
        self.assertEqual(eq_single[0]["algoParams"], [("adaptivePriority", "Urgent")])

        nid = iter(range(100, 120))
        groups = build_split_bracket_order_specs(spec, req, lambda: next(nid))
        self.assertEqual(len(groups), 2)
        for g in groups:
            self.assertEqual([o["transmit"] for o in g], [False, False, True])
            self.assertEqual(g[0]["totalQuantity"], 1)

    def test_sim_split_bracket_auto_breakeven_modify_and_flatten(self):
        risk = RiskConfig(auto_breakeven_on_tp1=True, split_bracket=True, click_debounce_ms=0)
        sim = SimExecutionEngine(risk)
        sim.update_market("MNQ", 21450.00, 21449.75, 21450.00)

        # Fat-finger check
        ok, msg, _ = sim.place_order("MNQ", "BUY", "LMT", 1, limit_price=21400.00)
        self.assertFalse(ok)
        self.assertIn("Fat-finger", msg)

        # Split bracket entry
        ok, msg, orders = sim.place_bracket(
            BracketRequest(
                symbol="MNQ",
                action="BUY",
                qty=2,
                entry_type="MKT",
                stop_price=21447.00,
                tp1_price=21452.00,
                tp2_price=21456.00,
                split_bracket=True,
            )
        )
        self.assertTrue(ok, msg)
        self.assertEqual(sim.get_position("MNQ").qty, 2)

        # Modify TP2 in-place (same orderId)
        tp2 = [o for o in orders if o.role == "TP2"][0]
        ok, _, mod = sim.modify_order(OrderModifyRequest(order_id=tp2.order_id, symbol="MNQ", new_price=21457.00))
        self.assertTrue(ok)
        self.assertEqual(mod.order_id, tp2.order_id)
        self.assertEqual(mod.limit_price, 21457.00)

        # Trigger TP1 fill -> SL2 should auto-move to breakeven (21450.00)
        sim.update_market("MNQ", 21452.00, 21451.75, 21452.00)
        self.assertEqual(sim.get_position("MNQ").qty, 1)
        sl2 = [o for o in sim.get_open_orders("MNQ") if o.role == "SL2"][0]
        self.assertEqual(sl2.stop_price, 21450.00)

        # Reverse is locked by default
        ok, _ = sim.reverse_position("MNQ")
        self.assertFalse(ok)

        # Flatten + Cancel All kill switch
        res = sim.flatten_and_cancel_all("MNQ")
        self.assertEqual(res["flattened_positions"], 1)
        self.assertEqual(sim.get_position("MNQ").qty, 0)
        self.assertEqual(len(sim.get_open_orders("MNQ")), 0)

    def test_sim_parent_cancel_cascades_children_and_child_cancels_sibling(self):
        risk = RiskConfig(split_bracket=True, click_debounce_ms=0)
        sim = SimExecutionEngine(risk)
        sim.update_market("MNQ", 21450.00, 21449.75, 21450.00)
        ok, _, orders = sim.place_bracket(
            BracketRequest(
                symbol="MNQ", action="BUY", qty=2, entry_type="LMT",
                entry_price=21448.00, stop_price=21445.00,
                tp1_price=21451.00, tp2_price=21454.00, split_bracket=True,
            )
        )
        self.assertTrue(ok)
        self.assertEqual(len(sim.get_open_orders("MNQ")), 6)
        # Cancelling first parent ENTRY must cancel its TP1 + SL1 children (6 -> 3)
        entries = [o for o in orders if o.role == "ENTRY"]
        sim.cancel_order(entries[0].order_id)
        self.assertEqual(len(sim.get_open_orders("MNQ")), 3)
        # Cancelling remaining ENTRY cancels TP2 + SL2 (3 -> 0)
        sim.cancel_order(entries[1].order_id)
        self.assertEqual(len(sim.get_open_orders("MNQ")), 0)

        # Child leg cancel cascades to OCA sibling
        ok2, _, o2 = sim.place_bracket(
            BracketRequest(
                symbol="MNQ", action="BUY", qty=1, entry_type="MKT",
                stop_price=21445.00, tp1_price=21452.00, split_bracket=False,
            )
        )
        self.assertTrue(ok2)
        tp = [o for o in o2 if o.role == "TP"][0]
        sim.cancel_order(tp.order_id)
        self.assertEqual(len(sim.get_open_orders("MNQ")), 0)

    def test_sim_split_bracket_without_auto_breakeven(self):
        risk = RiskConfig(auto_breakeven_on_tp1=False, split_bracket=True, click_debounce_ms=0)
        sim = SimExecutionEngine(risk)
        sim.update_market("MNQ", 21450.00, 21449.75, 21450.00)
        ok, _, _ = sim.place_bracket(
            BracketRequest(
                symbol="MNQ", action="BUY", qty=2, entry_type="MKT",
                stop_price=21447.00, tp1_price=21452.00, tp2_price=21456.00, split_bracket=True,
            )
        )
        self.assertTrue(ok)
        # TP1 fills -> SL2 MUST stay at original 21447.00 (NOT moved to breakeven 21450.00)
        sim.update_market("MNQ", 21452.00, 21451.75, 21452.00)
        self.assertEqual(sim.get_position("MNQ").qty, 1)
        sl2 = [o for o in sim.get_open_orders("MNQ") if o.role == "SL2"][0]
        self.assertEqual(sl2.stop_price, 21447.00)

    def test_bracket_side_invariants_and_micro_futures_cap(self):
        risk = RiskConfig(click_debounce_ms=0)
        sim = SimExecutionEngine(risk)
        sim.update_market("MNQ", 21450.00, 21449.75, 21450.00)

        # BUY stop >= entry must be rejected
        ok, msg, _ = sim.place_bracket(
            BracketRequest(symbol="MNQ", action="BUY", qty=2, entry_type="LMT", entry_price=21450.00, stop_price=21450.00, tp1_price=21454.00)
        )
        self.assertFalse(ok)
        self.assertIn("below entry", msg)

        ok, msg, _ = sim.place_bracket(
            BracketRequest(symbol="MNQ", action="BUY", qty=2, entry_type="LMT", entry_price=21450.00, stop_price=21452.00, tp1_price=21454.00)
        )
        self.assertFalse(ok)
        self.assertIn("below entry", msg)

        # SELL stop <= entry must be rejected
        ok, msg, _ = sim.place_bracket(
            BracketRequest(symbol="MNQ", action="SELL", qty=2, entry_type="LMT", entry_price=21450.00, stop_price=21448.00, tp1_price=21446.00)
        )
        self.assertFalse(ok)
        self.assertIn("above entry", msg)

        # Micro-futures cap allows MNQ $250 risk to scale cleanly while full-size NQ stays capped at 20
        mnq = resolve_instrument("MNQ")
        nq = resolve_instrument("NQ")
        self.assertTrue(mnq.is_micro_future)
        self.assertFalse(nq.is_micro_future)
        self.assertEqual(risk.max_qty_for(mnq), 100)
        self.assertEqual(risk.max_qty_for(nq), 20)
        # MNQ 12 ticks (3.00 pts * $2 = $6/ct) -> floor(250 / 6) = 41
        self.assertEqual(compute_risk_qty(250.0, 21450.0, 21447.0, multiplier=mnq.multiplier, max_qty=risk.max_qty_for(mnq)), 41)
        # MNQ 16 ticks (4.00 pts * $2 = $8/ct) -> floor(250 / 8) = 31
        self.assertEqual(compute_risk_qty(250.0, 21450.0, 21446.0, multiplier=mnq.multiplier, max_qty=risk.max_qty_for(mnq)), 31)
        # Full-size NQ stays capped at 20
        self.assertEqual(compute_risk_qty(10000.0, 21450.0, 21447.0, multiplier=nq.multiplier, max_qty=risk.max_qty_for(nq)), 20)

    def test_equity_pct_fat_finger_override_and_session_tifs(self):
        risk = RiskConfig(fat_finger_equity_pct=5.0, fat_finger_ticks=40, max_notional_usd=25_000.0, click_debounce_ms=0)
        sim = SimExecutionEngine(risk)
        sim.update_market("NVDA", 140.00, 139.99, 140.00)

        # 2.3% away ($3.22 below $140) is ALLOWED under 5% equity fat-finger guard (used to fail at 40 ticks!)
        ok, msg, _ = sim.place_order("NVDA", "BUY", "LMT", 10, limit_price=136.78)
        self.assertTrue(ok, msg)

        # 8.3% away ($11.62 below $140) is BLOCKED unless override_fat_finger=True
        ok, msg, _ = sim.place_order("NVDA", "BUY", "LMT", 10, limit_price=128.38)
        self.assertFalse(ok)
        self.assertIn("Fat-finger guard", msg)
        self.assertIn("%", msg)

        ok, msg, _ = sim.place_order("NVDA", "BUY", "LMT", 10, limit_price=128.38, override_fat_finger=True)
        self.assertTrue(ok, msg)

        # Futures remain tick-based and respect override_fat_finger
        sim.update_market("MNQ", 21450.00, 21449.75, 21450.00)
        ok, msg, _ = sim.place_order("MNQ", "BUY", "LMT", 1, limit_price=21430.00)  # 80 ticks > 40
        self.assertFalse(ok)
        self.assertIn("ticks", msg)
        ok, msg, _ = sim.place_order("MNQ", "BUY", "LMT", 1, limit_price=21430.00, override_fat_finger=True)
        self.assertTrue(ok, msg)

        # Notional cap helper math on $140 equity with $25k cap -> max 178 shares
        eq_spec = resolve_instrument("NVDA")
        notional_cap = int(risk.max_notional_usd // (140.0 * eq_spec.multiplier))
        self.assertEqual(compute_risk_qty(250.0, 140.0, 139.0, multiplier=1.0, max_qty=min(1000, notional_cap)), 178)

        # Session TIF / outsideRth rules in build_single_order_spec
        erl = build_single_order_spec(eq_spec, "BUY", "LMT", 10, limit_price=140.0, tif="ERL", outside_rth=True)
        self.assertEqual(erl["tif"], "ERL")
        self.assertFalse(erl["outsideRth"])

        epd = build_single_order_spec(eq_spec, "BUY", "LMT", 10, limit_price=140.0, tif="EPD", outside_rth=True)
        self.assertEqual(epd["tif"], "EPD")
        self.assertTrue(epd["outsideRth"])

        gtc = build_single_order_spec(eq_spec, "BUY", "LMT", 10, limit_price=140.0, tif="GTC", outside_rth=True)
        self.assertEqual(gtc["tif"], "GTC")
        self.assertTrue(gtc["outsideRth"])

        mnq = resolve_instrument("MNQ")
        fut_epd = build_single_order_spec(mnq, "BUY", "LMT", 1, limit_price=21450.0, tif="EPD", outside_rth=True)
        self.assertEqual(fut_epd["tif"], "EPD")
        self.assertFalse(fut_epd["outsideRth"])


if __name__ == "__main__":
    unittest.main()
