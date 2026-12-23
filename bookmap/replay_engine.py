"""Synthetic realistic order-flow generator, Parquet session replayer & Sim Matching Engine."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import pyarrow.parquet as pq

from .config import (
    InstrumentSpec,
    RiskConfig,
    quantize_price,
    resolve_instrument,
)
from .protocol import (
    BookLevel,
    BracketRequest,
    L2Snapshot,
    OrderModifyRequest,
    OrderState,
    PositionState,
    TradeTick,
)


class PreTradeRiskGuard:
    """Shared non-negotiable pre-trade safety guard for BOTH IBKR Exec and Sim Engine."""

    def __init__(self, risk: RiskConfig) -> None:
        self.risk = risk
        self._last_click_ts: Dict[str, float] = {}
        self.realized_daily_pnl: float = 0.0

    def check_connection_gate(self, is_live: bool, account_id: str = "") -> Tuple[bool, str]:
        if is_live:
            if not self.risk.live_armed:
                return False, "Live trading is locked. Enable the Live Arm toggle first."
            if account_id.upper().startswith("DU"):
                return False, f"Port mismatch: account {account_id} is Paper (DU*) on a Live port."
        else:
            if account_id and not account_id.upper().startswith("DU") and account_id != "SIM":
                return False, f"Account safety mismatch: non-paper account {account_id} on a Paper port."
        return True, "ok"

    def check_order(
        self,
        spec: InstrumentSpec,
        action: str,
        order_type: str,
        qty: int,
        ref_price: float,
        target_price: Optional[float] = None,
        override_fat_finger: bool = False,
        debounce_key: str = "",
        bypass_debounce: bool = False,
    ) -> Tuple[bool, str]:
        if qty <= 0:
            return False, f"Quantity must be positive (got {qty})."
        max_q = self.risk.max_qty_for(spec)
        if qty > max_q:
            return False, f"Order qty {qty} exceeds max allowed {max_q} for {spec.symbol}."

        if self.realized_daily_pnl <= -abs(self.risk.max_daily_loss_usd):
            return False, (
                f"Daily loss limit reached (${self.realized_daily_pnl:,.2f} <= "
                f"-${abs(self.risk.max_daily_loss_usd):,.2f})."
            )

        px_for_notional = target_price if (target_price and target_price > 0) else ref_price
        if px_for_notional > 0:
            notional = qty * px_for_notional * spec.multiplier
            # Futures notional can be high; cap equities strictly and allow futures by qty*margin proxy
            if not spec.is_future and notional > self.risk.max_notional_usd:
                return False, (
                    f"Notional ${notional:,.0f} exceeds max_notional_usd "
                    f"${self.risk.max_notional_usd:,.0f}."
                )

        eff_override = bool(override_fat_finger or self.risk.override_fat_finger)
        if (
            not eff_override
            and order_type != "MKT"
            and target_price is not None
            and target_price > 0
            and ref_price > 0
        ):
            if spec.is_future:
                dist_ticks = abs(target_price - ref_price) / spec.min_tick
                if dist_ticks > self.risk.fat_finger_ticks:
                    return False, (
                        f"Fat-finger guard: price {target_price} is {dist_ticks:.1f} ticks from BBO "
                        f"{ref_price} (limit {self.risk.fat_finger_ticks}). Enable 'Allow far from price' to override."
                    )
            else:
                dist_pct = abs(target_price - ref_price) / ref_price * 100.0
                if dist_pct > self.risk.fat_finger_equity_pct:
                    return False, (
                        f"Fat-finger guard: price {target_price} is {dist_pct:.2f}% from ref "
                        f"{ref_price} (limit {self.risk.fat_finger_equity_pct:.1f}%). Enable 'Allow far from price' to override."
                    )

        if not bypass_debounce and debounce_key:
            now = time.monotonic()
            prev = self._last_click_ts.get(debounce_key, 0.0)
            if (now - prev) * 1000.0 < self.risk.click_debounce_ms:
                return False, "Duplicate click debounced."
            self._last_click_ts[debounce_key] = now

        return True, "ok"

    @staticmethod
    def validate_bracket_prices(
        action: str,
        ref_entry: float,
        stop_price: float,
        tp1_price: Optional[float] = None,
        tp2_price: Optional[float] = None,
    ) -> Tuple[bool, str]:
        """Enforce strict side invariants for bracket SL and TP prices relative to entry."""
        if ref_entry <= 0 or stop_price <= 0:
            return True, "ok"
        act = action.upper()
        if act == "BUY":
            if stop_price >= ref_entry:
                return False, f"Invalid BUY bracket: stop-loss {stop_price} must be below entry {ref_entry}."
            if tp1_price is not None and tp1_price <= ref_entry:
                return False, f"Invalid BUY bracket: TP1 {tp1_price} must be above entry {ref_entry}."
            if tp2_price is not None and tp2_price <= ref_entry:
                return False, f"Invalid BUY bracket: TP2 {tp2_price} must be above entry {ref_entry}."
        elif act == "SELL":
            if stop_price <= ref_entry:
                return False, f"Invalid SELL bracket: stop-loss {stop_price} must be above entry {ref_entry}."
            if tp1_price is not None and tp1_price >= ref_entry:
                return False, f"Invalid SELL bracket: TP1 {tp1_price} must be below entry {ref_entry}."
            if tp2_price is not None and tp2_price >= ref_entry:
                return False, f"Invalid SELL bracket: TP2 {tp2_price} must be below entry {ref_entry}."
        return True, "ok"


class SimExecutionEngine:
    """Deterministic local matching engine matching the IBKR Exec client interface.

    Supports single orders, atomic brackets, 2-unit split brackets with TP1→BE auto-move,
    in-place orderId modification, scale-out, breakeven, reverse, cancel-level, and flatten.
    """

    def __init__(
        self,
        risk: RiskConfig,
        on_order_event: Optional[Callable[[OrderState], None]] = None,
        on_position_event: Optional[Callable[[PositionState], None]] = None,
    ) -> None:
        self.risk = risk
        self.guard = PreTradeRiskGuard(risk)
        self.on_order_event = on_order_event
        self.on_position_event = on_position_event

        self._next_order_id = 1001
        self._oca_seq = 1
        self.orders: Dict[int, OrderState] = {}
        self.positions: Dict[str, PositionState] = {}
        self._last_prices: Dict[str, float] = {}
        self._last_bbo: Dict[str, Tuple[float, float]] = {}

    def _alloc_id(self) -> int:
        oid = self._next_order_id
        self._next_order_id += 1
        return oid

    def _emit_order(self, order: OrderState) -> None:
        order.updated_ts_ns = time.time_ns()
        if self.on_order_event:
            self.on_order_event(order)

    def _emit_pos(self, pos: PositionState) -> None:
        if self.on_position_event:
            self.on_position_event(pos)

    def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderState]:
        active = {"PreSubmitted", "Submitted", "PendingSubmit"}
        return [
            o for o in self.orders.values()
            if o.status in active and (symbol is None or o.symbol == symbol)
        ]

    def get_position(self, symbol: str) -> PositionState:
        return self.positions.setdefault(symbol, PositionState(symbol=symbol, broker="SIM"))

    def get_all_positions(self) -> List[PositionState]:
        return list(self.positions.values())

    def update_market(self, symbol: str, last_price: float, bid: float = 0.0, ask: float = 0.0) -> None:
        spec = resolve_instrument(symbol)
        if last_price > 0:
            self._last_prices[symbol] = last_price
        if bid > 0 or ask > 0:
            self._last_bbo[symbol] = (bid or last_price, ask or last_price)

        pos = self.get_position(symbol)
        if last_price > 0:
            pos.market_price = last_price
            if pos.qty != 0:
                pos.unrealized_pnl = round(
                    (last_price - pos.avg_cost) * pos.qty * spec.multiplier, 2
                )
            else:
                pos.unrealized_pnl = 0.0

        # Evaluate working orders against current price
        for order in list(self.get_open_orders(symbol)):
            if order.status != "Submitted":
                continue
            filled = False
            fill_px = last_price
            if order.order_type == "MKT":
                fill_px = ask if (order.action == "BUY" and ask > 0) else (bid if (order.action == "SELL" and bid > 0) else last_price)
                filled = True
            elif order.order_type == "LMT" and order.limit_price is not None:
                if order.action == "BUY" and last_price <= order.limit_price:
                    fill_px = order.limit_price
                    filled = True
                elif order.action == "SELL" and last_price >= order.limit_price:
                    fill_px = order.limit_price
                    filled = True
            elif order.order_type in ("STP", "STP LMT") and order.stop_price is not None:
                if order.action == "BUY" and last_price >= order.stop_price:
                    fill_px = order.stop_price
                    filled = True
                elif order.action == "SELL" and last_price <= order.stop_price:
                    fill_px = order.stop_price
                    filled = True

            if filled and fill_px > 0:
                self._fill_order(order, fill_px, spec)

    def _fill_order(self, order: OrderState, fill_price: float, spec: InstrumentSpec) -> None:
        order.status = "Filled"
        order.filled_qty = order.qty
        order.avg_fill_price = quantize_price(fill_price, spec.min_tick)

        pos = self.get_position(order.symbol)
        signed_qty = order.qty if order.action == "BUY" else -order.qty
        old_qty = pos.qty

        if old_qty == 0:
            pos.qty = signed_qty
            pos.avg_cost = order.avg_fill_price
        elif (old_qty > 0 and signed_qty > 0) or (old_qty < 0 and signed_qty < 0):
            total_qty = old_qty + signed_qty
            pos.avg_cost = round(
                (abs(old_qty) * pos.avg_cost + abs(signed_qty) * order.avg_fill_price) / abs(total_qty),
                spec.price_decimals + 1,
            )
            pos.qty = total_qty
        else:
            # Closing or reversing
            closing_qty = min(abs(old_qty), abs(signed_qty))
            direction = 1.0 if old_qty > 0 else -1.0
            pnl = (order.avg_fill_price - pos.avg_cost) * closing_qty * direction * spec.multiplier
            pos.realized_pnl = round(pos.realized_pnl + pnl, 2)
            self.guard.realized_daily_pnl = round(self.guard.realized_daily_pnl + pnl, 2)
            new_qty = old_qty + signed_qty
            pos.qty = new_qty
            if new_qty == 0:
                pos.avg_cost = 0.0
                pos.unrealized_pnl = 0.0
            elif (new_qty > 0 and old_qty < 0) or (new_qty < 0 and old_qty > 0):
                pos.avg_cost = order.avg_fill_price

        pos.market_price = order.avg_fill_price
        if pos.qty != 0:
            pos.unrealized_pnl = round((pos.market_price - pos.avg_cost) * pos.qty * spec.multiplier, 2)

        self._emit_order(order)
        self._emit_pos(pos)

        # Activate child bracket legs if parent filled
        if order.role == "ENTRY":
            for child in list(self.orders.values()):
                if child.parent_id == order.order_id and child.status == "PreSubmitted":
                    child.status = "Submitted"
                    self._emit_order(child)

        # OCA cancellation for sibling leg
        if order.oca_group:
            for sib in list(self.orders.values()):
                if (
                    sib.order_id != order.order_id
                    and sib.oca_group == order.oca_group
                    and sib.status in ("PreSubmitted", "Submitted")
                ):
                    sib.status = "Cancelled"
                    self._emit_order(sib)

        # Auto-breakeven on TP1 fill for 2-unit split brackets
        if order.role == "TP1" and self.risk.auto_breakeven_on_tp1 and pos.qty != 0:
            self.move_stops_to_breakeven(order.symbol)

    def place_order(
        self,
        symbol: str,
        action: str,
        order_type: str,
        qty: int,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        tif: str = "DAY",
        adaptive: str = "Off",
        override_fat_finger: bool = False,
        bypass_debounce: bool = False,
    ) -> Tuple[bool, str, Optional[OrderState]]:
        spec = resolve_instrument(symbol)
        act = action.upper()
        otype = order_type.upper()
        ref = self._last_prices.get(symbol, spec.base_price)
        q_lmt = quantize_price(limit_price, spec.min_tick) if limit_price is not None else None
        q_stp = quantize_price(stop_price, spec.min_tick) if stop_price is not None else None
        target = q_lmt if q_lmt is not None else q_stp

        ok, msg = self.guard.check_order(
            spec=spec,
            action=act,
            order_type=otype,
            qty=qty,
            ref_price=ref,
            target_price=target,
            override_fat_finger=override_fat_finger,
            debounce_key=f"{symbol}:{act}:{otype}:{target}",
            bypass_debounce=bypass_debounce,
        )
        if not ok:
            return False, msg, None

        order = OrderState(
            order_id=self._alloc_id(),
            symbol=symbol.upper(),
            action=act,
            order_type=otype,
            qty=int(qty),
            status="Submitted",
            limit_price=q_lmt,
            stop_price=q_stp,
            tif=tif,
            role="ENTRY",
            adaptive=adaptive,
            transmit=True,
            broker="SIM",
            updated_ts_ns=time.time_ns(),
        )
        self.orders[order.order_id] = order
        self._emit_order(order)
        if otype == "MKT" and ref > 0:
            bid, ask = self._last_bbo.get(symbol, (ref, ref))
            self._fill_order(order, ask if act == "BUY" else bid, spec)
        return True, "ok", order

    def place_bracket(self, req: BracketRequest) -> Tuple[bool, str, List[OrderState]]:
        spec = resolve_instrument(req.symbol)
        act = req.action.upper()
        opp = "SELL" if act == "BUY" else "BUY"
        ref = self._last_prices.get(req.symbol, spec.base_price)
        q_entry = quantize_price(req.entry_price, spec.min_tick) if req.entry_price is not None else None
        q_stop = quantize_price(req.stop_price, spec.min_tick)
        q_tp1 = quantize_price(req.tp1_price, spec.min_tick) if req.tp1_price is not None else None
        q_tp2 = quantize_price(req.tp2_price, spec.min_tick) if req.tp2_price is not None else None

        ref_entry = q_entry if q_entry is not None else ref
        side_ok, side_msg = self.guard.validate_bracket_prices(act, ref_entry, q_stop, q_tp1, q_tp2)
        if not side_ok:
            return False, side_msg, []

        ok, msg = self.guard.check_order(
            spec=spec,
            action=act,
            order_type=req.entry_type.upper(),
            qty=req.qty,
            ref_price=ref,
            target_price=q_entry,
            override_fat_finger=req.override_fat_finger,
            debounce_key=f"bracket:{req.symbol}:{act}:{q_entry}:{req.qty}",
        )
        if not ok:
            return False, msg, []

        created: List[OrderState] = []
        if req.split_bracket and req.qty >= 2 and q_tp1 is not None and q_tp2 is not None:
            q1 = req.qty // 2
            q2 = req.qty - q1
            legs = [("1", q1, q_tp1, "TP1", "SL1"), ("2", q2, q_tp2, "TP2", "SL2")]
        else:
            tp = q_tp1 if q_tp1 is not None else q_tp2
            legs = [("", req.qty, tp, "TP", "SL")]

        for suffix, lqty, tp_px, tp_role, sl_role in legs:
            parent_id = self._alloc_id()
            oca = f"SIM_OCA_{self._oca_seq}"
            self._oca_seq += 1

            parent = OrderState(
                order_id=parent_id,
                symbol=req.symbol.upper(),
                action=act,
                order_type=req.entry_type.upper(),
                qty=int(lqty),
                status="Submitted",
                limit_price=q_entry if req.entry_type.upper() in ("LMT", "STP LMT") else None,
                stop_price=q_entry if req.entry_type.upper() in ("STP", "STP LMT") else None,
                tif=req.tif,
                role="ENTRY",
                adaptive=req.adaptive,
                transmit=False,
                broker="SIM",
                updated_ts_ns=time.time_ns(),
            )
            self.orders[parent.order_id] = parent
            created.append(parent)

            if tp_px is not None:
                tp_ord = OrderState(
                    order_id=self._alloc_id(),
                    parent_id=parent_id,
                    symbol=req.symbol.upper(),
                    action=opp,
                    order_type="LMT",
                    qty=int(lqty),
                    status="PreSubmitted",
                    limit_price=tp_px,
                    tif=req.tif,
                    oca_group=oca,
                    role=tp_role,
                    transmit=False,
                    broker="SIM",
                    updated_ts_ns=time.time_ns(),
                )
                self.orders[tp_ord.order_id] = tp_ord
                created.append(tp_ord)

            sl_ord = OrderState(
                order_id=self._alloc_id(),
                parent_id=parent_id,
                symbol=req.symbol.upper(),
                action=opp,
                order_type="STP",
                qty=int(lqty),
                status="PreSubmitted",
                stop_price=q_stop,
                tif=req.tif,
                oca_group=oca,
                role=sl_role,
                transmit=True,
                broker="SIM",
                updated_ts_ns=time.time_ns(),
            )
            self.orders[sl_ord.order_id] = sl_ord
            created.append(sl_ord)

        for o in created:
            self._emit_order(o)

        # Immediate fill for MKT entries
        if req.entry_type.upper() == "MKT" and ref > 0:
            bid, ask = self._last_bbo.get(req.symbol, (ref, ref))
            for o in created:
                if o.role == "ENTRY" and o.status == "Submitted":
                    self._fill_order(o, ask if act == "BUY" else bid, spec)

        return True, "ok", created

    def modify_order(self, req: OrderModifyRequest) -> Tuple[bool, str, Optional[OrderState]]:
        order = self.orders.get(int(req.order_id))
        if order is None:
            return False, f"Order {req.order_id} not found.", None
        if order.status not in ("PreSubmitted", "Submitted", "PendingSubmit"):
            return False, f"Order {req.order_id} is {order.status} and cannot be modified.", None

        spec = resolve_instrument(order.symbol)
        if req.new_qty is not None:
            if req.new_qty <= 0:
                return False, "new_qty must be positive.", None
            order.qty = int(req.new_qty)

        if req.new_order_type is not None and str(req.new_order_type).strip():
            new_ot = str(req.new_order_type).strip().upper()
            if new_ot not in ("LMT", "MKT", "STP", "STP LMT"):
                return False, f"Unsupported order type '{req.new_order_type}'.", None
            ref_px = (
                req.new_price
                if req.new_price is not None
                else (
                    req.new_stop_price
                    if req.new_stop_price is not None
                    else (order.limit_price or order.stop_price or self._last_prices.get(order.symbol, spec.base_price))
                )
            )
            order.order_type = new_ot
            if new_ot == "MKT":
                order.limit_price = None
                order.stop_price = None
                self._emit_order(order)
                ref = float(self._last_prices.get(order.symbol, spec.base_price) or ref_px or 0.0)
                if ref > 0:
                    bid, ask = self._last_bbo.get(order.symbol, (ref, ref))
                    self._fill_order(order, ask if order.action == "BUY" else bid, spec)
                return True, "modified_to_mkt_filled", order
            elif new_ot == "LMT":
                order.limit_price = quantize_price(float(ref_px), spec.min_tick) if ref_px else None
                order.stop_price = None
            elif new_ot == "STP":
                order.stop_price = quantize_price(float(ref_px), spec.min_tick) if ref_px else None
                order.limit_price = None
            else:  # STP LMT
                stp_val = req.new_stop_price if req.new_stop_price is not None else ref_px
                lmt_val = req.new_price if req.new_price is not None else ref_px
                order.stop_price = quantize_price(float(stp_val), spec.min_tick) if stp_val else None
                order.limit_price = quantize_price(float(lmt_val), spec.min_tick) if lmt_val else None
        else:
            if req.new_price is not None:
                qp = quantize_price(req.new_price, spec.min_tick)
                if order.order_type == "STP":
                    order.stop_price = qp
                elif order.order_type == "STP LMT":
                    order.limit_price = qp
                    if req.new_stop_price is None:
                        order.stop_price = qp
                else:
                    order.limit_price = qp
            if req.new_stop_price is not None:
                order.stop_price = quantize_price(req.new_stop_price, spec.min_tick)

        self._emit_order(order)
        return True, "modified_in_place", order

    def cancel_order(self, order_id: int) -> Tuple[bool, str]:
        order = self.orders.get(int(order_id))
        if order is None:
            return False, f"Order {order_id} not found."
        if order.status in ("Filled", "Cancelled"):
            return False, f"Order {order_id} already {order.status}."
        order.status = "Cancelled"
        self._emit_order(order)
        # Cascade-cancel all active child legs when parent ENTRY is cancelled
        if order.role == "ENTRY":
            for child in list(self.orders.values()):
                if child.parent_id == order.order_id and child.status in ("PreSubmitted", "Submitted", "PendingSubmit"):
                    child.status = "Cancelled"
                    self._emit_order(child)
        # Cascade-cancel active OCA sibling when one child leg is cancelled
        if order.oca_group:
            for sib in list(self.orders.values()):
                if (
                    sib.order_id != order.order_id
                    and sib.oca_group == order.oca_group
                    and sib.status in ("PreSubmitted", "Submitted", "PendingSubmit")
                ):
                    sib.status = "Cancelled"
                    self._emit_order(sib)
        return True, "cancelled"

    def cancel_price_level(self, symbol: str, price: float) -> int:
        spec = resolve_instrument(symbol)
        qp = quantize_price(price, spec.min_tick)
        count = 0
        for o in list(self.get_open_orders(symbol)):
            if o.status not in ("PreSubmitted", "Submitted", "PendingSubmit"):
                continue
            opx = o.stop_price if o.order_type == "STP" else o.limit_price
            if opx is not None and abs(opx - qp) < spec.min_tick * 0.5:
                ok, _ = self.cancel_order(o.order_id)
                if ok:
                    count += 1
        return count

    def cancel_all(self, symbol: Optional[str] = None) -> int:
        count = 0
        for o in self.get_open_orders(symbol):
            o.status = "Cancelled"
            self._emit_order(o)
            count += 1
        return count

    def trim_exit_orders_to_qty(self, symbol: str, target_qty: int, exit_action: str) -> Dict[str, int]:
        """Resize or cancel working protective exit orders so total SL/TP qty never exceeds remaining position."""
        sym = symbol.upper()
        act = exit_action.upper()
        tgt = max(0, int(target_qty))
        exits = [
            o for o in self.get_open_orders(sym)
            if o.action.upper() == act and (o.order_type in ("STP", "STP LMT") or o.parent_id != 0)
        ]
        sl_legs = [o for o in exits if o.order_type in ("STP", "STP LMT")]
        tp_legs = [o for o in exits if o.order_type == "LMT"]
        resized = 0
        cancelled = 0
        for group in (sl_legs, tp_legs):
            if not group:
                continue
            rem = tgt
            for o in sorted(group, key=lambda x: x.order_id):
                if rem <= 0:
                    o.status = "Cancelled"
                    self._emit_order(o)
                    cancelled += 1
                elif o.qty > rem:
                    o.qty = rem
                    self._emit_order(o)
                    resized += 1
                    rem = 0
                else:
                    rem -= o.qty
        return {"resized": resized, "cancelled": cancelled}

    def move_stops_to_breakeven(self, symbol: str) -> int:
        pos = self.get_position(symbol)
        if pos.qty == 0 or pos.avg_cost <= 0:
            return 0
        spec = resolve_instrument(symbol)
        be = quantize_price(pos.avg_cost, spec.min_tick)
        exit_action = "SELL" if pos.qty > 0 else "BUY"
        abs_qty = abs(int(pos.qty))
        moved = 0
        for o in self.get_open_orders(symbol):
            if o.order_type in ("STP", "STP LMT") and o.action.upper() == exit_action:
                o.stop_price = be
                if o.qty > abs_qty:
                    o.qty = abs_qty
                self._emit_order(o)
                moved += 1
        return moved

    def scale_out_pct(
        self, symbol: str, pct: float
    ) -> Tuple[bool, str, int, int, Dict[str, int], Optional[OrderState]]:
        p = float(pct)
        if p <= 0.0 or p > 100.0:
            return False, f"Close percent must be between 1 and 100 (got {pct}).", 0, 0, {"resized": 0, "cancelled": 0}, None
        pos = self.get_position(symbol)
        if pos.qty == 0:
            return False, f"No open position in {symbol}.", 0, 0, {"resized": 0, "cancelled": 0}, None
        abs_q = abs(int(pos.qty))
        sq = abs_q if p >= 100.0 else min(abs_q, max(1, int(round(abs_q * (p / 100.0)))))
        opp = "SELL" if pos.qty > 0 else "BUY"
        rem_qty = max(0, abs_q - sq)
        ok, msg, order = self.place_order(symbol, opp, "MKT", sq, override_fat_finger=True, bypass_debounce=True)
        trimmed = self.trim_exit_orders_to_qty(symbol, rem_qty, opp) if ok else {"resized": 0, "cancelled": 0}
        return ok, msg, sq, rem_qty, trimmed, order

    def scale_out_half(self, symbol: str) -> Tuple[bool, str]:
        ok, msg, _, _, _, _ = self.scale_out_pct(symbol, 50.0)
        return ok, msg

    def reverse_position(self, symbol: str) -> Tuple[bool, str]:
        if not self.risk.reverse_unlocked:
            return False, "Reverse action is locked in Risk Settings."
        pos = self.get_position(symbol)
        if pos.qty == 0:
            return False, f"No open position in {symbol}."
        self.cancel_all(symbol)
        opp = "SELL" if pos.qty > 0 else "BUY"
        ok, msg, _ = self.place_order(symbol, opp, "MKT", abs(pos.qty) * 2, bypass_debounce=True)
        return ok, msg

    def flatten_and_cancel_all(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        cancelled = self.cancel_all(symbol)
        flattened = 0
        targets = [symbol] if symbol else list(self.positions.keys())
        for sym in targets:
            pos = self.get_position(sym)
            if pos.qty != 0:
                opp = "SELL" if pos.qty > 0 else "BUY"
                ok, _, _ = self.place_order(sym, opp, "MKT", abs(pos.qty), bypass_debounce=True)
                if ok:
                    flattened += 1
        return {"cancelled_orders": cancelled, "flattened_positions": flattened}


class SyntheticFeedGenerator:
    """Produces realistic persistent L2 liquidity rails, institutional walls, pulls, sweeps, and trades."""

    def __init__(self, spec: InstrumentSpec, seed: int = 42, depth_rows: Optional[int] = None) -> None:
        self.spec = spec
        self.rng = random.Random(seed)
        self.mt = spec.min_tick
        self.depth_rows = max(10, min(50, int(depth_rows))) if depth_rows is not None else max(14, min(30, spec.num_rows))
        self.base_sz = 18.0 if spec.is_future else 320.0
        self.anchor_tk = int(round(spec.base_price / self.mt))
        self.mid_tk = self.anchor_tk
        self.step_idx = 0

        # Persistent integer-tick resting liquidity maps so heatmap displays clean horizontal rails
        self.resting_bids: Dict[int, float] = {}
        self.resting_asks: Dict[int, float] = {}
        # Active institutional walls: tick_idx -> {side, size, life_left}
        self.walls: Dict[int, Dict[str, Any]] = {}
        self._init_resting_book()

    def _px(self, tk: int) -> float:
        return quantize_price(tk * self.mt, self.mt)

    def _init_resting_book(self) -> None:
        span = max(28, self.depth_rows + 8)
        for off in range(1, span):
            self.resting_bids[self.mid_tk - off] = round(max(4.0, self.rng.gauss(self.base_sz, self.base_sz * 0.22)))
            self.resting_asks[self.mid_tk + off] = round(max(4.0, self.rng.gauss(self.base_sz, self.base_sz * 0.22)))
        # Seed 3 unmistakable persistent institutional walls (above & below price)
        ask_w1 = self.mid_tk + 5
        ask_w2 = self.mid_tk + 11
        bid_w1 = self.mid_tk - 5
        bid_w2 = self.mid_tk - 10
        self.walls[ask_w1] = {"side": "ask", "size": round(self.base_sz * 5.8), "life": 75}
        self.walls[ask_w2] = {"side": "ask", "size": round(self.base_sz * 7.2), "life": 120}
        self.walls[bid_w1] = {"side": "bid", "size": round(self.base_sz * 5.6), "life": 80}
        self.walls[bid_w2] = {"side": "bid", "size": round(self.base_sz * 6.8), "life": 115}
        self.resting_asks[ask_w1] = self.walls[ask_w1]["size"]
        self.resting_asks[ask_w2] = self.walls[ask_w2]["size"]
        self.resting_bids[bid_w1] = self.walls[bid_w1]["size"]
        self.resting_bids[bid_w2] = self.walls[bid_w2]["size"]

    def _evolve_walls(self, bb_tk: int, ba_tk: int) -> None:
        for tk in list(self.walls.keys()):
            w = self.walls[tk]
            w["life"] -= 1
            # Small realistic jitter on active wall size (stays clearly bright & horizontal)
            if self.rng.random() < 0.15:
                w["size"] = round(max(self.base_sz * 4.2, w["size"] + self.rng.gauss(0, self.base_sz * 0.18)))
            target_map = self.resting_bids if w["side"] == "bid" else self.resting_asks
            target_map[tk] = w["size"]
            # Pull or refresh wall after its lifetime expires or once breached
            breached = (w["side"] == "bid" and tk > bb_tk) or (w["side"] == "ask" and tk < ba_tk)
            if w["life"] <= 0 or breached:
                target_map[tk] = round(max(4.0, self.rng.gauss(self.base_sz, self.base_sz * 0.25)))
                del self.walls[tk]

        # Maintain 3–4 persistent walls around the current market
        while len(self.walls) < 4:
            side = "ask" if sum(1 for w in self.walls.values() if w["side"] == "ask") < 2 else "bid"
            off = self.rng.randint(4, 12)
            tk = (ba_tk + off) if side == "ask" else (bb_tk - off)
            if tk in self.walls:
                continue
            sz = round(self.base_sz * self.rng.uniform(4.8, 7.6))
            self.walls[tk] = {"side": side, "size": sz, "life": self.rng.randint(60, 140)}
            (self.resting_bids if side == "bid" else self.resting_asks)[tk] = sz

    def next_step(self, ts_ns: Optional[int] = None) -> Tuple[List[BookLevel], List[BookLevel], List[TradeTick]]:
        now_ns = int(ts_ns or time.time_ns())
        self.step_idx += 1

        # Smooth mean-reverting tick walk (mostly 0 or ±1 tick; occasional 3-tick sweep)
        drift_p = (self.anchor_tk - self.mid_tk) * 0.03
        move = 0
        r = self.rng.random()
        if self.step_idx % 95 == 0:
            move = self.rng.choice([-3, 3])
        elif r < 0.22:
            move = 1 if self.rng.random() < (0.5 + max(-0.25, min(0.25, drift_p))) else -1
        self.mid_tk += move

        bb_tk = self.mid_tk - 1
        ba_tk = self.mid_tk

        # Incrementally evolve only ~20% of resting levels so liquidity bands look smooth & persistent
        for i in range(max(self.depth_rows + 8, 22)):
            btk = bb_tk - i
            atk = ba_tk + i
            if btk not in self.resting_bids:
                self.resting_bids[btk] = round(max(4.0, self.rng.gauss(self.base_sz, self.base_sz * 0.22)))
            elif btk not in self.walls and self.rng.random() < 0.20:
                cur = self.resting_bids[btk]
                nxt = cur + (self.base_sz - cur) * 0.14 + self.rng.gauss(0, self.base_sz * 0.10)
                self.resting_bids[btk] = round(max(3.0, nxt))

            if atk not in self.resting_asks:
                self.resting_asks[atk] = round(max(4.0, self.rng.gauss(self.base_sz, self.base_sz * 0.22)))
            elif atk not in self.walls and self.rng.random() < 0.20:
                cur = self.resting_asks[atk]
                nxt = cur + (self.base_sz - cur) * 0.14 + self.rng.gauss(0, self.base_sz * 0.10)
                self.resting_asks[atk] = round(max(3.0, nxt))

        # Generate trades and consume realistic size from BBO
        trades: List[TradeTick] = []
        if self.step_idx % 95 == 0:
            s_dir = "buy" if move > 0 else "sell"
            for k in range(4):
                tk = (ba_tk - 2 + k) if s_dir == "buy" else (bb_tk + 2 - k)
                sz = round(self.base_sz * self.rng.uniform(0.9, 2.1))
                trades.append(TradeTick(now_ns + k * 20_000_000, self.spec.symbol, "synthetic", self._px(tk), sz, s_dir))
        else:
            n_trades = self.rng.randint(1, 3)
            for k in range(n_trades):
                side = "buy" if self.rng.random() < 0.50 else "sell"
                tk = ba_tk if side == "buy" else bb_tk
                sz = max(1.0, round(self.rng.expovariate(1.0 / (self.base_sz * 0.42))))
                trades.append(TradeTick(now_ns + k * 10_000_000, self.spec.symbol, "synthetic", self._px(tk), sz, side))
                # Consume small fraction at BBO (with reload floor)
                if side == "buy" and tk not in self.walls and tk in self.resting_asks:
                    self.resting_asks[tk] = round(max(3.0, self.resting_asks[tk] - sz * 0.35))
                elif side == "sell" and tk not in self.walls and tk in self.resting_bids:
                    self.resting_bids[tk] = round(max(3.0, self.resting_bids[tk] - sz * 0.35))

        # Evolve & prune distant resting levels
        self._evolve_walls(bb_tk, ba_tk)
        if self.step_idx % 25 == 0:
            prune_r = max(45, self.depth_rows + 20)
            self.resting_bids = {k: v for k, v in self.resting_bids.items() if abs(k - self.mid_tk) <= prune_r}
            self.resting_asks = {k: v for k, v in self.resting_asks.items() if abs(k - self.mid_tk) <= prune_r}

        n_rows = self.depth_rows
        bids = [
            BookLevel(price=self._px(bb_tk - i), size=self.resting_bids.get(bb_tk - i, round(self.base_sz)))
            for i in range(n_rows)
        ]
        asks = [
            BookLevel(price=self._px(ba_tk + i), size=self.resting_asks.get(ba_tk + i, round(self.base_sz)))
            for i in range(n_rows)
        ]
        return bids, asks, trades


class ParquetReplayFeed:
    """Loads recorded Bookmap Parquet sessions (`_l2.parquet` / `_trades.parquet`) for replay."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.rows: List[Dict[str, Any]] = []
        self.cursor: int = 0
        self.speed: float = 1.0
        self.playing: bool = False
        if self.path.exists():
            tbl = pq.read_table(self.path)
            self.rows = tbl.to_pylist()

    def next_event(self) -> Optional[Tuple[str, Dict[str, Any]]]:
        if not self.rows or self.cursor >= len(self.rows):
            return None
        row = self.rows[self.cursor]
        self.cursor += 1
        if "bids_json" in row and "asks_json" in row:
            return "l2", row
        if "price" in row and "size" in row:
            return "trade", row
        return "other", row

    def seek(self, ratio: float) -> None:
        if not self.rows:
            self.cursor = 0
            return
        clamped = max(0.0, min(1.0, float(ratio)))
        self.cursor = int(clamped * (len(self.rows) - 1))

    @staticmethod
    def parse_l2_row(row: Dict[str, Any]) -> Tuple[List[BookLevel], List[BookLevel]]:
        raw_b = json.loads(row.get("bids_json", "[]"))
        raw_a = json.loads(row.get("asks_json", "[]"))
        bids = [BookLevel(price=float(p), size=float(s)) for p, s in raw_b]
        asks = [BookLevel(price=float(p), size=float(s)) for p, s in raw_a]
        return bids, asks
