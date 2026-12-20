"""IBKR dedicated Execution client (`clientId=301`, `readonly=False`).

Provides:
- Pure unit-testable atomic order builders (`build_single_order_spec`, `build_bracket_order_specs`,
  `build_split_bracket_order_specs`) guaranteeing `transmit=False` on initial legs and
  `transmit=True` strictly on the final child leg.
- In-place order modification via existing `orderId` (no cancel-and-resubmit gap).
- Optional IBKR `Adaptive` algo (`Normal`/`Urgent`/`Patient`).
- Shared `PreTradeRiskGuard` enforcing Paper (`DU*`) vs Live (`live_armed`) account verification,
  fat-finger distance, daily loss cap, and click debounce.
- Real-time event callbacks (`orderStatusEvent`, `execDetailsEvent`, `positionEvent`) pushing
  un-coalesced updates (<50 ms) straight to the WebSocket broadcaster.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import IBKRConfig, InstrumentSpec, RiskConfig, quantize_price, resolve_instrument
from .protocol import BracketRequest, OrderModifyRequest, OrderState, PositionState
from .replay_engine import PreTradeRiskGuard

logger = logging.getLogger("bookmap.ib_exec")


def build_single_order_spec(
    spec: InstrumentSpec,
    action: str,
    order_type: str,
    qty: int,
    limit_price: Optional[float] = None,
    stop_price: Optional[float] = None,
    tif: str = "DAY",
    outside_rth: bool = True,
    adaptive: str = "Off",
    transmit: bool = True,
    order_id: Optional[int] = None,
    parent_id: int = 0,
    oca_group: str = "",
) -> Dict[str, Any]:
    """Pure builder producing quantized IBKR order parameters."""
    act = action.upper()
    otype = order_type.upper()
    eff_tif = str(tif or "DAY").upper()
    # CME/COMEX/NYMEX Futures natively trade ~23h and emit Warning 2109 on outsideRth=True.
    # IBKR ERL (Early 20:00–21:00 ET) orders should not stack outsideRth=True.
    eff_outside_rth = False if (spec.is_future or eff_tif == "ERL") else bool(outside_rth)
    d: Dict[str, Any] = {
        "orderId": order_id,
        "parentId": int(parent_id),
        "action": act,
        "orderType": otype,
        "totalQuantity": int(qty),
        "tif": eff_tif,
        "outsideRth": eff_outside_rth,
        "transmit": bool(transmit),
        "ocaGroup": oca_group,
        "ocaType": 1 if oca_group else 0,
        "adaptive": adaptive,
    }
    if otype in ("LMT", "STP LMT") and limit_price is not None:
        d["lmtPrice"] = quantize_price(limit_price, spec.min_tick)
    if otype in ("STP", "STP LMT") and stop_price is not None:
        d["auxPrice"] = quantize_price(stop_price, spec.min_tick)
    if (
        adaptive in ("Normal", "Urgent", "Patient")
        and otype in ("LMT", "MKT")
        and not spec.is_future
        and spec.exchange == "SMART"
    ):
        d["algoStrategy"] = "Adaptive"
        d["algoParams"] = [("adaptivePriority", adaptive)]
    return d


def build_bracket_order_specs(
    spec: InstrumentSpec,
    req: BracketRequest,
    parent_id: int,
    tp_id: int,
    sl_id: int,
    oca_group: str,
    qty_override: Optional[int] = None,
    tp_price_override: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Build atomic 3-leg bracket: parent `transmit=False`, TP `transmit=False`, SL `transmit=True`."""
    qty = int(qty_override if qty_override is not None else req.qty)
    act = req.action.upper()
    opp = "SELL" if act == "BUY" else "BUY"
    tp_px = tp_price_override if tp_price_override is not None else (req.tp1_price or req.tp2_price)

    parent = build_single_order_spec(
        spec=spec,
        action=act,
        order_type=req.entry_type,
        qty=qty,
        limit_price=req.entry_price if req.entry_type.upper() in ("LMT", "STP LMT") else None,
        stop_price=req.entry_price if req.entry_type.upper() in ("STP", "STP LMT") else None,
        tif=req.tif,
        outside_rth=req.outside_rth,
        adaptive=req.adaptive,
        transmit=False,
        order_id=parent_id,
    )
    legs = [parent]
    # Do NOT set manual ocaGroup/ocaType on IBKR bracket children: TWS auto-links children
    # sharing parentId into an internal OCA group. Manually setting ocaGroup triggers
    # IBKR Error 10326/10327 ("OCA group revision is not allowed") on child SL/TP drag-modify!
    if tp_px is not None and tp_px > 0:
        tp = build_single_order_spec(
            spec=spec,
            action=opp,
            order_type="LMT",
            qty=qty,
            limit_price=tp_px,
            tif=req.tif,
            outside_rth=req.outside_rth,
            transmit=False,
            order_id=tp_id,
            parent_id=parent_id,
            oca_group="",
        )
        legs.append(tp)

    sl = build_single_order_spec(
        spec=spec,
        action=opp,
        order_type="STP",
        qty=qty,
        stop_price=req.stop_price,
        tif=req.tif,
        outside_rth=req.outside_rth,
        transmit=True,  # Strictly final child transmits the entire bracket atomically!
        order_id=sl_id,
        parent_id=parent_id,
        oca_group="",
    )
    legs.append(sl)
    return legs


def build_split_bracket_order_specs(
    spec: InstrumentSpec,
    req: BracketRequest,
    id_alloc: Callable[[], int],
    oca_prefix: str = "BM_OCA",
) -> List[List[Dict[str, Any]]]:
    """Build 2-unit split bracket: Unit 1 (TP1 + SL1) & Unit 2 (TP2 Runner + SL2)."""
    if req.qty < 2 or not req.tp1_price or not req.tp2_price:
        return [
            build_bracket_order_specs(
                spec=spec,
                req=req,
                parent_id=id_alloc(),
                tp_id=id_alloc(),
                sl_id=id_alloc(),
                oca_group=f"{oca_prefix}_{int(time.time()*1000)%100000}_1",
            )
        ]
    q1 = req.qty // 2
    q2 = req.qty - q1
    ts_tag = int(time.time() * 1000) % 100000
    g1 = build_bracket_order_specs(
        spec=spec,
        req=req,
        parent_id=id_alloc(),
        tp_id=id_alloc(),
        sl_id=id_alloc(),
        oca_group=f"{oca_prefix}_{ts_tag}_1",
        qty_override=q1,
        tp_price_override=req.tp1_price,
    )
    g2 = build_bracket_order_specs(
        spec=spec,
        req=req,
        parent_id=id_alloc(),
        tp_id=id_alloc(),
        sl_id=id_alloc(),
        oca_group=f"{oca_prefix}_{ts_tag}_2",
        qty_override=q2,
        tp_price_override=req.tp2_price,
    )
    return [g1, g2]


def _dict_to_ib_order(d: Dict[str, Any]) -> Any:
    from ib_async import Order, TagValue

    o = Order()
    if d.get("orderId") is not None:
        o.orderId = int(d["orderId"])
    o.parentId = int(d.get("parentId", 0))
    o.action = d["action"]
    o.orderType = d["orderType"]
    o.totalQuantity = int(d["totalQuantity"])
    o.tif = d.get("tif", "DAY")
    o.outsideRth = bool(d.get("outsideRth", True))
    o.transmit = bool(d.get("transmit", True))
    if d.get("ocaGroup"):
        o.ocaGroup = d["ocaGroup"]
        o.ocaType = int(d.get("ocaType", 1))
    if "lmtPrice" in d:
        o.lmtPrice = float(d["lmtPrice"])
    if "auxPrice" in d:
        o.auxPrice = float(d["auxPrice"])
    if d.get("algoStrategy") == "Adaptive":
        o.algoStrategy = "Adaptive"
        o.algoParams = [TagValue(k, v) for k, v in d.get("algoParams", [])]
    return o


class IBExecClient:
    """Dedicated IBKR Execution client (`readonly=False`, `clientId=301`)."""

    def __init__(
        self,
        config: IBKRConfig,
        risk: RiskConfig,
        on_order_event: Optional[Callable[[OrderState], None]] = None,
        on_position_event: Optional[Callable[[PositionState], None]] = None,
        on_error: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.risk = risk
        self.guard = PreTradeRiskGuard(risk)
        self.on_order_event = on_order_event
        self.on_position_event = on_position_event
        self.on_error = on_error

        self.ib: Any = None
        self.connected: bool = False
        self.account_id: str = ""
        self.last_error: str = ""
        self.errors: List[Dict[str, Any]] = []
        self._contract_cache: Dict[str, Any] = {}
        self._role_by_order_id: Dict[int, str] = {}
        self._trades_by_order_id: Dict[int, Any] = {}
        self._last_prices: Dict[str, float] = {}
        self._last_bbo: Dict[str, Tuple[float, float]] = {}

    def update_market_ref(self, symbol: str, last_price: float, bid: float = 0.0, ask: float = 0.0) -> None:
        if last_price > 0:
            self._last_prices[symbol.upper()] = last_price
        if bid > 0 or ask > 0:
            self._last_bbo[symbol.upper()] = (bid or last_price, ask or last_price)

    async def connect(self) -> Tuple[bool, str]:
        if self.connected and self.ib and self.ib.isConnected():
            return True, "already_connected"
        try:
            from ib_async import IB
        except ImportError as exc:
            self.last_error = str(exc)
            return False, f"ib_async unavailable: {exc}"

        port = self.config.resolve_port()
        self.ib = IB()
        self.ib.orderStatusEvent += self._on_order_status
        self.ib.openOrderEvent += self._on_order_status
        self.ib.cancelOrderEvent += self._on_order_status
        self.ib.execDetailsEvent += self._on_exec_details
        self.ib.positionEvent += self._on_position
        self.ib.errorEvent += self._on_ib_error
        self.ib.disconnectedEvent += self._on_disconnected
        try:
            await self.ib.connectAsync(
                self.config.host,
                port,
                clientId=self.config.exec_client_id,
                timeout=self.config.connect_timeout_sec,
                readonly=False,
            )
            self.connected = bool(self.ib.isConnected())
            if not self.connected:
                return False, "connect_failed"

            accounts = list(self.ib.managedAccounts() or [])
            self.account_id = accounts[0] if accounts else ""
            # Enforce Paper vs Live account-prefix verification immediately on connect
            ok, gate_msg = self.guard.check_connection_gate(
                is_live=self.config.is_live_port,
                account_id=self.account_id,
            )
            if not ok and self.config.is_live_port and self.account_id.upper().startswith("DU"):
                await self.disconnect()
                self.last_error = gate_msg
                return False, gate_msg

            self.last_error = ""
            if self.config.exec_client_id == 0:
                try:
                    self.ib.reqAutoOpenOrders(True)
                except Exception:
                    pass
            await self.ib.reqOpenOrdersAsync()
            return True, f"connected:{port}:{self.account_id}"
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            return False, str(exc)

    def _on_ib_error(self, reqId: int, errorCode: int, errorString: str, contract: Any = None) -> None:
        # Ignore benign informational farm notices (>= 2100)
        if 2100 <= errorCode < 2200:
            return
        sym = getattr(contract, "symbol", "") if contract else ""
        # IBKR code 202 ("Order Canceled") is informational confirmation, not an error
        if errorCode == 202:
            level = "info"
        elif errorCode < 1000 or errorCode >= 10000:
            level = "error"
        else:
            level = "warn"
        rec = {
            "ts_ns": time.time_ns(),
            "level": level,
            "code": int(errorCode),
            "order_id": int(reqId) if reqId and reqId > 0 else 0,
            "symbol": sym,
            "message": str(errorString),
        }
        if level != "info":
            self.last_error = f"[{errorCode}] {errorString}"
        self.errors.append(rec)
        if len(self.errors) > 30:
            self.errors = self.errors[-30:]
        if self.on_error and level != "info":
            self.on_error(rec)

    def _on_disconnected(self) -> None:
        self.connected = False
        self._contract_cache.clear()
        self._trades_by_order_id.clear()

    async def disconnect(self) -> None:
        if self.ib and self.ib.isConnected():
            try:
                self.ib.disconnect()
            except Exception:
                pass
        self._on_disconnected()

    def _trade_to_state(self, trade: Any) -> OrderState:
        o = trade.order
        st = trade.orderStatus
        sym = str(getattr(trade.contract, "symbol", "")).upper()
        oid = int(o.orderId)
        return OrderState(
            order_id=oid,
            parent_id=int(getattr(o, "parentId", 0) or 0),
            symbol=sym,
            action=str(o.action),
            order_type=str(o.orderType),
            qty=int(o.totalQuantity),
            filled_qty=int(getattr(st, "filled", 0) or 0),
            limit_price=float(o.lmtPrice) if getattr(o, "lmtPrice", None) not in (None, 0, 1.7976931348623157e308) else None,
            stop_price=float(o.auxPrice) if getattr(o, "auxPrice", None) not in (None, 0, 1.7976931348623157e308) else None,
            avg_fill_price=float(getattr(st, "avgFillPrice", 0.0) or 0.0),
            status=str(getattr(st, "status", "PendingSubmit")),
            tif=str(getattr(o, "tif", "DAY")),
            oca_group=str(getattr(o, "ocaGroup", "") or ""),
            role=self._role_by_order_id.get(oid, "ENTRY"),
            adaptive=str(getattr(o, "algoStrategy", "Off") or "Off"),
            transmit=bool(getattr(o, "transmit", True)),
            broker="IBKR",
            updated_ts_ns=time.time_ns(),
        )

    def _on_order_status(self, trade: Any) -> None:
        oid = int(trade.order.orderId)
        self._trades_by_order_id[oid] = trade
        if self.on_order_event:
            self.on_order_event(self._trade_to_state(trade))

    def _on_exec_details(self, trade: Any, fill: Any) -> None:
        oid = int(trade.order.orderId)
        role = self._role_by_order_id.get(oid, "")
        sym = str(getattr(trade.contract, "symbol", "")).upper()
        if role == "TP1" and self.risk.auto_breakeven_on_tp1:
            asyncio.create_task(self.move_stops_to_breakeven(sym))

    def _on_position(self, pos: Any) -> None:
        sym = str(getattr(pos.contract, "symbol", "")).upper()
        ps = PositionState(
            symbol=sym,
            qty=int(pos.position),
            avg_cost=float(pos.avgCost),
            market_price=self._last_prices.get(sym, 0.0),
            broker="IBKR",
        )
        if self.on_position_event:
            self.on_position_event(ps)

    async def qualify_contract(self, spec: InstrumentSpec) -> Tuple[Any, InstrumentSpec]:
        eff_exch = (
            "OVERNIGHT"
            if (not spec.is_future and (self.risk.equity_overnight_routing or spec.exchange == "OVERNIGHT"))
            else spec.exchange
        )
        key = f"{spec.symbol}:{spec.sec_type}:{eff_exch}"
        if key in self._contract_cache:
            return self._contract_cache[key]
        from ib_async import Future, Stock

        if spec.is_future:
            probe = Future(symbol=spec.symbol, exchange=spec.exchange, currency=spec.currency)
            details = await self.ib.reqContractDetailsAsync(probe)
            today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
            active = [
                d for d in details
                if getattr(d.contract, "lastTradeDateOrContractMonth", "99999999") >= today_str
            ]
            active.sort(key=lambda d: getattr(d.contract, "lastTradeDateOrContractMonth", "99999999"))
            chosen = active[0] if active else details[0]
            contract = chosen.contract
            spec = InstrumentSpec(
                **{
                    **spec.__dict__,
                    "min_tick": float(getattr(chosen, "minTick", spec.min_tick) or spec.min_tick),
                    "multiplier": float(getattr(contract, "multiplier", spec.multiplier) or spec.multiplier),
                }
            )
        else:
            contract = Stock(spec.symbol, eff_exch, spec.currency)
            qualified = await self.ib.qualifyContractsAsync(contract)
            contract = qualified[0]
        self._contract_cache[key] = (contract, spec)
        return contract, spec

    def get_open_orders(self, symbol: Optional[str] = None) -> List[OrderState]:
        if not self.ib or not self.connected:
            return []
        inactive = {"PendingCancel", "Cancelled", "Filled", "Inactive", "ApiCancelled"}
        out: List[OrderState] = []
        for t in self.ib.openTrades():
            st = str(getattr(t.orderStatus, "status", ""))
            if st in inactive:
                continue
            sym = str(getattr(t.contract, "symbol", "")).upper()
            if symbol is None or sym == symbol.upper():
                out.append(self._trade_to_state(t))
        return out

    async def sync_open_orders(self, symbol: Optional[str] = None) -> List[OrderState]:
        """Force re-sync open orders from TWS so UI never loses a live order."""
        if not self.ib or not self.connected:
            return []
        await self.ib.reqOpenOrdersAsync()
        orders = self.get_open_orders(symbol)
        if self.on_order_event:
            for o in orders:
                self.on_order_event(o)
        return orders

    def get_all_positions(self) -> List[PositionState]:
        if not self.ib or not self.connected:
            return []
        out: List[PositionState] = []
        for p in self.ib.positions():
            sym = str(getattr(p.contract, "symbol", "")).upper()
            out.append(
                PositionState(
                    symbol=sym,
                    qty=int(p.position),
                    avg_cost=float(p.avgCost),
                    market_price=self._last_prices.get(sym, 0.0),
                    broker="IBKR",
                )
            )
        return out

    async def place_order(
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
    ) -> Tuple[bool, str, Optional[OrderState]]:
        if not self.connected:
            return False, "IBKR EXEC not connected.", None
        ok, gmsg = self.guard.check_connection_gate(self.config.is_live_port, self.account_id)
        if not ok:
            return False, gmsg, None

        spec = resolve_instrument(symbol)
        contract, spec = await self.qualify_contract(spec)
        ref = self._last_prices.get(spec.symbol, 0.0)
        target = limit_price if limit_price is not None else stop_price
        ok, omsg = self.guard.check_order(
            spec=spec,
            action=action.upper(),
            order_type=order_type.upper(),
            qty=qty,
            ref_price=ref,
            target_price=target,
            override_fat_finger=bool(override_fat_finger or self.risk.override_fat_finger),
            debounce_key=f"{spec.symbol}:{action}:{order_type}:{target}",
        )
        if not ok:
            return False, omsg, None

        d = build_single_order_spec(
            spec=spec,
            action=action,
            order_type=order_type,
            qty=qty,
            limit_price=limit_price,
            stop_price=stop_price,
            tif=tif,
            outside_rth=self.risk.allow_outside_rth,
            adaptive=adaptive,
            transmit=True,
            order_id=self.ib.client.getReqId(),
        )
        order = _dict_to_ib_order(d)
        trade = self.ib.placeOrder(contract, order)
        self._trades_by_order_id[int(order.orderId)] = trade
        self._role_by_order_id[int(order.orderId)] = "ENTRY"
        st = self._trade_to_state(trade)
        if self.on_order_event:
            self.on_order_event(st)
        return True, "ok", st

    async def place_bracket(self, req: BracketRequest) -> Tuple[bool, str, List[OrderState]]:
        if not self.connected:
            return False, "IBKR EXEC not connected.", []
        ok, gmsg = self.guard.check_connection_gate(self.config.is_live_port, self.account_id)
        if not ok:
            return False, gmsg, []

        spec = resolve_instrument(req.symbol)
        contract, spec = await self.qualify_contract(spec)
        ref = self._last_prices.get(spec.symbol, 0.0)
        ref_entry = req.entry_price if req.entry_price is not None else ref
        side_ok, side_msg = self.guard.validate_bracket_prices(
            req.action.upper(), ref_entry, req.stop_price, req.tp1_price, req.tp2_price
        )
        if not side_ok:
            return False, side_msg, []
        ok, omsg = self.guard.check_order(
            spec=spec,
            action=req.action.upper(),
            order_type=req.entry_type.upper(),
            qty=req.qty,
            ref_price=ref,
            target_price=req.entry_price,
            override_fat_finger=bool(req.override_fat_finger or self.risk.override_fat_finger),
            debounce_key=f"bracket:{spec.symbol}:{req.action}:{req.entry_price}:{req.qty}",
        )
        if not ok:
            return False, omsg, []

        groups = (
            build_split_bracket_order_specs(spec, req, self.ib.client.getReqId)
            if req.split_bracket
            else [
                build_bracket_order_specs(
                    spec,
                    req,
                    parent_id=self.ib.client.getReqId(),
                    tp_id=self.ib.client.getReqId(),
                    sl_id=self.ib.client.getReqId(),
                    oca_group=f"BM_OCA_{int(time.time()*1000)%100000}",
                )
            ]
        )

        created: List[OrderState] = []
        for g_idx, grp in enumerate(groups, 1):
            for leg in grp:
                o = _dict_to_ib_order(leg)
                trade = self.ib.placeOrder(contract, o)
                oid = int(o.orderId)
                self._trades_by_order_id[oid] = trade
                if leg["parentId"] == 0:
                    self._role_by_order_id[oid] = "ENTRY"
                elif leg["orderType"] == "LMT":
                    self._role_by_order_id[oid] = f"TP{g_idx}" if len(groups) > 1 else "TP"
                else:
                    self._role_by_order_id[oid] = f"SL{g_idx}" if len(groups) > 1 else "SL"
                st = self._trade_to_state(trade)
                created.append(st)
                if self.on_order_event:
                    self.on_order_event(st)
        return True, "ok", created

    async def modify_order(self, req: OrderModifyRequest) -> Tuple[bool, str, Optional[OrderState]]:
        if not self.connected:
            return False, "IBKR EXEC not connected.", None
        trade = self._trades_by_order_id.get(int(req.order_id))
        if trade is None:
            for t in self.ib.openTrades():
                if int(t.order.orderId) == int(req.order_id):
                    trade = t
                    break
        if trade is None:
            return False, f"Order {req.order_id} not found.", None

        cur_st = str(getattr(trade.orderStatus, "status", ""))
        if cur_st in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
            return False, f"Order {req.order_id} is {cur_st} and cannot be modified.", None

        spec = resolve_instrument(req.symbol)
        contract, spec = await self.qualify_contract(spec)
        # Mutate ib_async's tracked trade.order object directly in-place so ib_async
        # sends the update on the existing orderId AND reflects the new price/transmit immediately!
        o = trade.order
        otype = str(o.orderType).upper()
        o.transmit = True
        o.outsideRth = False if spec.is_future else bool(getattr(o, "outsideRth", True))
        if req.new_qty is not None:
            o.totalQuantity = int(req.new_qty)

        if otype == "STP":
            raw_stp = req.new_stop_price if req.new_stop_price is not None else (
                req.new_price if req.new_price is not None else getattr(o, "auxPrice", None)
            )
            if raw_stp is not None:
                o.auxPrice = quantize_price(float(raw_stp), spec.min_tick)
        elif otype == "STP LMT":
            raw_lmt = req.new_price if req.new_price is not None else getattr(o, "lmtPrice", None)
            raw_stp = req.new_stop_price if req.new_stop_price is not None else getattr(o, "auxPrice", None)
            if raw_lmt is not None:
                o.lmtPrice = quantize_price(float(raw_lmt), spec.min_tick)
            if raw_stp is not None:
                o.auxPrice = quantize_price(float(raw_stp), spec.min_tick)
        else:
            raw_lmt = req.new_price if req.new_price is not None else getattr(o, "lmtPrice", None)
            if raw_lmt is not None:
                o.lmtPrice = quantize_price(float(raw_lmt), spec.min_tick)

        err_count_before = len(self.errors)
        updated = self.ib.placeOrder(contract, o)
        self._trades_by_order_id[int(o.orderId)] = updated
        st = self._trade_to_state(updated)
        if self.on_order_event:
            self.on_order_event(st)

        # Confirm briefly that TWS accepted the modification; re-sync if TWS flagged an error
        await asyncio.sleep(0.15)
        new_errs = [
            e for e in self.errors[err_count_before:]
            if e.get("order_id") == int(o.orderId) and e.get("level") == "error"
        ]
        cur_status = str(getattr(updated.orderStatus, "status", ""))
        if new_errs or cur_status in ("Inactive", "Cancelled"):
            await self.sync_open_orders(spec.symbol)
            msg = new_errs[-1]["message"] if new_errs else f"Modify rejected ({cur_status}); re-synced TWS"
            return False, msg, None

        st_final = self._trade_to_state(updated)
        if self.on_order_event:
            self.on_order_event(st_final)
        return True, "modified_in_place", st_final

    async def cancel_order(self, order_id: int) -> Tuple[bool, str]:
        if not self.connected:
            return False, "IBKR EXEC not connected."
        trade = self._trades_by_order_id.get(int(order_id))
        if trade is None:
            for t in self.ib.openTrades():
                if int(t.order.orderId) == int(order_id):
                    trade = t
                    break
        if trade is None:
            return False, f"Order {order_id} not found."
        self.ib.cancelOrder(trade.order)
        return True, "cancel_sent"

    async def cancel_price_level(self, symbol: str, price: float) -> int:
        spec = resolve_instrument(symbol)
        qp = quantize_price(price, spec.min_tick)
        count = 0
        for t in list(self.ib.openTrades()):
            if str(getattr(t.contract, "symbol", "")).upper() != spec.symbol:
                continue
            opx = t.order.auxPrice if t.order.orderType == "STP" else t.order.lmtPrice
            if opx is not None and abs(float(opx) - qp) < spec.min_tick * 0.5:
                self.ib.cancelOrder(t.order)
                count += 1
        return count

    async def cancel_all(self, symbol: Optional[str] = None) -> int:
        if not self.connected:
            return 0
        if symbol is None:
            self.ib.reqGlobalCancel()
            return len(self.ib.openTrades())
        count = 0
        for t in list(self.ib.openTrades()):
            if str(getattr(t.contract, "symbol", "")).upper() == symbol.upper():
                self.ib.cancelOrder(t.order)
                count += 1
        return count

    async def trim_exit_orders_to_qty(self, symbol: str, target_qty: int, exit_action: str) -> Dict[str, int]:
        """Resize or cancel working protective exit orders so total SL/TP qty never exceeds remaining position."""
        if not self.connected or not self.ib:
            return {"resized": 0, "cancelled": 0}
        await self.sync_open_orders(symbol)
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
            # Keep orders in orderId sequence; cancel or shrink excess legs from the end
            for o in sorted(group, key=lambda x: x.order_id):
                if rem <= 0:
                    ok, _ = await self.cancel_order(o.order_id)
                    if ok:
                        cancelled += 1
                elif o.qty > rem:
                    ok, _, _ = await self.modify_order(OrderModifyRequest(order_id=o.order_id, symbol=sym, new_qty=rem))
                    if ok:
                        resized += 1
                    rem = 0
                else:
                    rem -= o.qty
        return {"resized": resized, "cancelled": cancelled}

    async def move_stops_to_breakeven(self, symbol: str) -> int:
        if not self.connected:
            return 0
        await self.sync_open_orders(symbol)
        sym = symbol.upper()
        pos = next((p for p in self.get_all_positions() if p.symbol == sym), None)
        if not pos or pos.qty == 0 or pos.avg_cost <= 0:
            return 0
        spec = resolve_instrument(symbol)
        exit_action = "SELL" if pos.qty > 0 else "BUY"
        be = quantize_price(pos.avg_cost / (spec.multiplier if spec.is_future and pos.avg_cost > 100000 else 1.0), spec.min_tick)
        moved = 0
        abs_qty = abs(int(pos.qty))
        for o in self.get_open_orders(sym):
            if o.order_type in ("STP", "STP LMT") and o.action.upper() == exit_action:
                safe_qty = min(int(o.qty), abs_qty) if o.qty > abs_qty else None
                ok, _, _ = await self.modify_order(
                    OrderModifyRequest(order_id=o.order_id, symbol=sym, new_stop_price=be, new_qty=safe_qty)
                )
                if ok:
                    moved += 1
        return moved

    async def flatten_and_cancel_all(self, symbol: Optional[str] = None) -> Dict[str, Any]:
        cancelled = await self.cancel_all(symbol)
        # Wait briefly for TWS cancel/fill confirmations so we never over-flatten a just-stopped position
        await asyncio.sleep(0.25)
        flattened = 0
        for p in self.get_all_positions():
            if symbol and p.symbol != symbol.upper():
                continue
            if p.qty != 0:
                opp = "SELL" if p.qty > 0 else "BUY"
                ok, _, _ = await self.place_order(p.symbol, opp, "MKT", abs(p.qty), override_fat_finger=True)
                if ok:
                    flattened += 1
        return {"cancelled_orders": cancelled, "flattened_positions": flattened}

    def status(self) -> Dict[str, Any]:
        return {
            "connected": self.connected,
            "host": self.config.host,
            "port": self.config.resolve_port(),
            "target": self.config.target,
            "is_live_port": self.config.is_live_port,
            "client_id": self.config.exec_client_id,
            "readonly": False,
            "account_id": self.account_id,
            "live_armed": self.risk.live_armed,
            "last_error": self.last_error,
            "errors": self.errors[-10:],
        }
