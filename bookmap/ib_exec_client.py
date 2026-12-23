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
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import IBKRConfig, InstrumentSpec, RiskConfig, canonical_symbol_from_ib_contract, quantize_price, resolve_instrument
from .protocol import BracketRequest, OrderModifyRequest, OrderState, PositionState
from .replay_engine import PreTradeRiskGuard

logger = logging.getLogger("bookmap.ib_exec")

DEFAULT_PEER_EXEC_URLS: Dict[int, str] = {
    301: "http://127.0.0.1:8798",  # Bookmap Studio
    321: "http://127.0.0.1:8799",  # Live Charts & DAS Studio
}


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
    is_take_profit: bool = False,
) -> Dict[str, Any]:
    """Pure builder producing quantized IBKR order parameters."""
    act = action.upper()
    otype = order_type.upper()
    eff_tif = str(tif or "DAY").upper()
    is_stop_order = otype in ("STP", "STP LMT")
    is_tp_limit = (otype == "LMT") and (bool(is_take_profit) or int(parent_id) != 0)
    # Futures stop orders (entry or SL) and all take-profit LMT orders (except equity ERL)
    # must always allow outside RTH so protection/exits stay active across all sessions.
    if spec.is_future:
        if is_stop_order or is_tp_limit:
            eff_outside_rth = True
        else:
            eff_outside_rth = False if eff_tif == "ERL" else bool(outside_rth)
    else:
        if eff_tif == "ERL":
            eff_outside_rth = False
        elif is_tp_limit:
            eff_outside_rth = True
        else:
            eff_outside_rth = bool(outside_rth)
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
            is_take_profit=True,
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


def _normalize_ibkr_avg_cost(contract: Any, spec: InstrumentSpec, raw_avg_cost: float) -> Tuple[float, float]:
    """Normalize IBKR avgCost to unit price and return (unit_avg_cost, multiplier).

    For futures, IBKR reports avgCost = entry_price * multiplier (e.g. NNQ mult=0.2
    reports 5653.66 for 28268.30; MNQ mult=2.0 reports 56536.60). Equities report unit price.
    """
    is_fut = spec.is_future or str(getattr(contract, "secType", "")).upper() == "FUT"
    if is_fut:
        raw_mult = getattr(contract, "multiplier", None)
        try:
            mult = float(raw_mult) if raw_mult not in (None, "") else float(spec.multiplier or 1.0)
        except (TypeError, ValueError):
            mult = float(spec.multiplier or 1.0)
        if mult <= 0:
            mult = 1.0
        return (float(raw_avg_cost) / mult, mult)
    return (float(raw_avg_cost), 1.0)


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
        self._portfolio_pnl: Dict[str, Tuple[float, float, float]] = {}  # sym -> (upnl, rpnl, mkt_px)
        self.peer_exec_urls: Dict[int, str] = dict(DEFAULT_PEER_EXEC_URLS)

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
        self.ib.updatePortfolioEvent += self._on_portfolio_item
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
            await self.ib.reqAllOpenOrdersAsync()
            return True, f"connected:{port}:{self.account_id}"
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            return False, str(exc)

    def _on_ib_error(self, reqId: int, errorCode: int, errorString: str, contract: Any = None) -> None:
        # Ignore benign informational farm notices (>= 2100)
        if 2100 <= errorCode < 2200:
            return
        sym = canonical_symbol_from_ib_contract(contract) if contract else ""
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
        sym = canonical_symbol_from_ib_contract(trade.contract)
        raw_oid = int(getattr(o, "orderId", 0) or 0)
        perm_id = int(getattr(o, "permId", 0) or 0)
        oid = raw_oid if raw_oid != 0 else perm_id
        parent_id = int(getattr(o, "parentId", 0) or 0)
        otype = str(o.orderType).upper()
        role = self._role_by_order_id.get(oid)
        if not role:
            if otype in ("STP", "STP LMT"):
                is_exit = parent_id != 0
                if not is_exit and self.ib and self.connected:
                    for p in self.ib.positions():
                        psym = canonical_symbol_from_ib_contract(p.contract)
                        pq = int(getattr(p, "position", 0) or 0)
                        if psym == sym and ((pq > 0 and str(o.action).upper() == "SELL") or (pq < 0 and str(o.action).upper() == "BUY")):
                            is_exit = True
                            break
                role = "SL" if is_exit else "ENTRY"
            elif otype == "LMT" and parent_id != 0:
                role = "TP"
            else:
                role = "ENTRY"
        return OrderState(
            order_id=oid,
            parent_id=parent_id,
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
            role=role,
            adaptive=str(getattr(o, "algoStrategy", "Off") or "Off"),
            transmit=bool(getattr(o, "transmit", True)),
            broker="IBKR",
            client_id=int(getattr(o, "clientId", 0) or 0),
            updated_ts_ns=time.time_ns(),
        )

    def _on_order_status(self, trade: Any) -> None:
        oid = int(getattr(trade.order, "orderId", 0) or 0)
        cid = int(getattr(trade.order, "clientId", 0) or 0)
        if cid == int(self.config.exec_client_id) and oid > 0:
            self._trades_by_order_id[oid] = trade
        if self.on_order_event:
            self.on_order_event(self._trade_to_state(trade))

    def _on_exec_details(self, trade: Any, fill: Any) -> None:
        oid = int(trade.order.orderId)
        role = self._role_by_order_id.get(oid, "")
        sym = canonical_symbol_from_ib_contract(trade.contract)
        if role == "TP1" and self.risk.auto_breakeven_on_tp1:
            asyncio.create_task(self.move_stops_to_breakeven(sym))

    def _build_position_state(self, contract: Any, qty_val: Any, raw_avg_cost: Any) -> PositionState:
        sym = canonical_symbol_from_ib_contract(contract)
        spec = resolve_instrument(sym)
        qty = int(qty_val)
        unit_avg, mult = _normalize_ibkr_avg_cost(contract, spec, float(raw_avg_cost or 0.0))
        pf_upnl, pf_rpnl, pf_mkt = self._portfolio_pnl.get(sym, (0.0, 0.0, 0.0))
        mkt_px = float(self._last_prices.get(sym, 0.0) or pf_mkt or 0.0)
        if qty != 0 and unit_avg > 0 and mkt_px > 0:
            upnl = round((mkt_px - unit_avg) * qty * mult, 2)
        else:
            upnl = round(float(pf_upnl or 0.0), 2)
        return PositionState(
            symbol=sym,
            qty=qty,
            avg_cost=round(unit_avg, 6),
            unrealized_pnl=upnl,
            realized_pnl=round(float(pf_rpnl or 0.0), 2),
            market_price=mkt_px,
            broker="IBKR",
        )

    def _on_portfolio_item(self, item: Any) -> None:
        sym = canonical_symbol_from_ib_contract(item.contract)
        upnl = float(getattr(item, "unrealizedPNL", 0.0) or 0.0)
        rpnl = float(getattr(item, "realizedPNL", 0.0) or 0.0)
        mkt_px = float(getattr(item, "marketPrice", 0.0) or 0.0)
        self._portfolio_pnl[sym] = (upnl, rpnl, mkt_px)
        ps = self._build_position_state(item.contract, item.position, item.averageCost)
        if self.on_position_event:
            self.on_position_event(ps)

    def _on_position(self, pos: Any) -> None:
        ps = self._build_position_state(pos.contract, pos.position, pos.avgCost)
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
            kwargs: Dict[str, Any] = {
                "symbol": spec.ib_query_symbol,
                "exchange": spec.exchange,
                "currency": spec.currency,
            }
            if spec.trading_class:
                kwargs["tradingClass"] = spec.trading_class
            probe = Future(**kwargs)
            details = await self.ib.reqContractDetailsAsync(probe)
            if not details:
                raise RuntimeError(f"No IBKR contract details for future {spec.symbol} on {spec.exchange}")
            # Prefer contracts matching expected multiplier so symbols never pick an alternate contract size
            tol = max(1e-6, spec.multiplier * 0.01)
            mult_matches = [
                d for d in details
                if getattr(d.contract, "multiplier", None) not in (None, "")
                and abs(float(d.contract.multiplier) - spec.multiplier) <= tol
            ]
            if mult_matches:
                details = mult_matches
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
            sym = canonical_symbol_from_ib_contract(t.contract)
            if symbol is None or sym == symbol.upper():
                out.append(self._trade_to_state(t))
        return out

    @staticmethod
    def _trade_key(trade: Any) -> Tuple[int, int, int]:
        o = trade.order
        perm_id = int(getattr(o, "permId", 0) or 0)
        if perm_id != 0:
            return (1, perm_id, 0)
        return (0, int(getattr(o, "clientId", 0) or 0), int(getattr(o, "orderId", 0) or 0))

    def _find_open_trade(self, order_id: int, client_id: Optional[int] = None) -> Optional[Any]:
        inactive = {"PendingCancel", "Cancelled", "Filled", "Inactive", "ApiCancelled"}
        own_cid = int(self.config.exec_client_id)
        oid_int = int(order_id)
        if client_id is None or int(client_id) == own_cid:
            cached = self._trades_by_order_id.get(oid_int)
            if cached is not None:
                c_st = str(getattr(cached.orderStatus, "status", ""))
                c_cid = int(getattr(cached.order, "clientId", 0) or 0)
                if c_st not in inactive and c_cid == own_cid:
                    return cached
        fallback = None
        for t in self.ib.openTrades():
            st = str(getattr(t.orderStatus, "status", ""))
            if st in inactive:
                continue
            o = t.order
            raw_oid = int(getattr(o, "orderId", 0) or 0)
            perm_id = int(getattr(o, "permId", 0) or 0)
            t_cid = int(getattr(o, "clientId", 0) or 0)
            matches_id = (raw_oid == oid_int) or (raw_oid == 0 and perm_id == oid_int)
            if not matches_id:
                continue
            if client_id is not None:
                if t_cid == int(client_id):
                    return t
                continue
            if t_cid == own_cid:
                return t
            if fallback is None:
                fallback = t
        return fallback

    async def _proxy_peer_post(
        self, owner_cid: int, path: str, payload: Dict[str, Any]
    ) -> Tuple[bool, str, Dict[str, Any]]:
        base = self.peer_exec_urls.get(int(owner_cid))
        if not base or int(owner_cid) == int(self.config.exec_client_id):
            return (
                False,
                f"Order is owned by IBKR clientId={owner_cid}; TWS API only allows the owning client (or Master API Client ID) to modify/cancel it.",
                {},
            )

        def _do_post() -> Tuple[bool, str, Dict[str, Any]]:
            url = f"{base.rstrip('/')}{path}"
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    parsed = json.loads(resp.read().decode("utf-8"))
                    ok = bool(parsed.get("ok", resp.status == 200))
                    msg = str(parsed.get("error") or parsed.get("message") or "")
                    return ok, msg, parsed
            except urllib.error.HTTPError as exc:
                raw = exc.read().decode("utf-8", errors="ignore")
                try:
                    parsed = json.loads(raw)
                    msg = str(parsed.get("error") or parsed.get("detail") or f"HTTP {exc.code}")
                except Exception:
                    msg = raw or f"HTTP {exc.code}"
                return False, f"Peer clientId={owner_cid} rejected: {msg}", {}
            except Exception as exc:
                return False, f"Could not reach owning app for clientId={owner_cid} ({base}): {exc}", {}

        return await asyncio.to_thread(_do_post)

    async def sync_open_orders(self, symbol: Optional[str] = None) -> List[OrderState]:
        """Force re-sync open orders across ALL IBKR clients/TWS and prune stale cross-client ghosts."""
        if not self.ib or not self.connected:
            return []
        inactive = {"PendingCancel", "Cancelled", "Filled", "Inactive", "ApiCancelled"}
        live_trades = await self.ib.reqAllOpenOrdersAsync()
        if live_trades is None:
            live_trades = []
        live_keys = {self._trade_key(t) for t in live_trades}
        own_cid = int(self.config.exec_client_id)

        # TWS does not push Filled/Cancelled callbacks to non-owning clients, so prune any
        # cached trade absent from the authoritative reqAllOpenOrdersAsync snapshot.
        for t in list(self.ib.openTrades()):
            if self._trade_key(t) not in live_keys:
                cur_st = str(getattr(t.orderStatus, "status", ""))
                if cur_st not in inactive:
                    filled_qty = float(getattr(t.orderStatus, "filled", 0) or 0)
                    t.orderStatus.status = "Filled" if filled_qty > 0 else "Cancelled"
                t_oid = int(getattr(t.order, "orderId", 0) or 0)
                t_cid = int(getattr(t.order, "clientId", 0) or 0)
                if t_cid == own_cid and self._trades_by_order_id.get(t_oid) is t:
                    self._trades_by_order_id.pop(t_oid, None)
                if self.on_order_event:
                    self.on_order_event(self._trade_to_state(t))

        # Rebuild local own-client trade cache strictly from live authoritative orders
        refreshed_own: Dict[int, Any] = {}
        for t in live_trades:
            t_oid = int(getattr(t.order, "orderId", 0) or 0)
            t_cid = int(getattr(t.order, "clientId", 0) or 0)
            t_st = str(getattr(t.orderStatus, "status", ""))
            if t_cid == own_cid and t_oid > 0 and t_st not in inactive:
                refreshed_own[t_oid] = t
        self._trades_by_order_id = refreshed_own

        orders = self.get_open_orders(symbol)
        if self.on_order_event:
            for o in orders:
                self.on_order_event(o)
        return orders

    def get_all_positions(self) -> List[PositionState]:
        if not self.ib or not self.connected:
            return []
        try:
            for item in self.ib.portfolio():
                sym = canonical_symbol_from_ib_contract(item.contract)
                self._portfolio_pnl[sym] = (
                    float(getattr(item, "unrealizedPNL", 0.0) or 0.0),
                    float(getattr(item, "realizedPNL", 0.0) or 0.0),
                    float(getattr(item, "marketPrice", 0.0) or 0.0),
                )
        except Exception:
            pass
        return [self._build_position_state(p.contract, p.position, p.avgCost) for p in self.ib.positions()]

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

        # Treat standalone position-reducing LMT orders as take-profit orders (always allow outside RTH)
        is_tp = False
        if order_type.upper() == "LMT":
            pos = next((p for p in self.get_all_positions() if p.symbol == spec.symbol), None)
            if pos and ((pos.qty > 0 and action.upper() == "SELL") or (pos.qty < 0 and action.upper() == "BUY")):
                is_tp = True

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
            is_take_profit=is_tp,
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
        trade = self._find_open_trade(int(req.order_id), client_id=req.client_id)
        if trade is None:
            await self.sync_open_orders(req.symbol)
            trade = self._find_open_trade(int(req.order_id), client_id=req.client_id)
        if trade is None:
            return False, f"Order {req.order_id} not found.", None

        cur_st = str(getattr(trade.orderStatus, "status", ""))
        if cur_st in ("Filled", "Cancelled", "ApiCancelled", "Inactive"):
            return False, f"Order {req.order_id} is {cur_st} and cannot be modified.", None

        owner_cid = int(getattr(trade.order, "clientId", 0) or 0)
        own_cid = int(self.config.exec_client_id)
        if owner_cid != own_cid:
            item = {
                "order_id": int(getattr(trade.order, "orderId", 0) or req.order_id),
                "symbol": str(req.symbol or canonical_symbol_from_ib_contract(trade.contract)).upper(),
                "new_price": req.new_price,
                "new_stop_price": req.new_stop_price,
                "new_qty": req.new_qty,
                "new_order_type": req.new_order_type,
                "override_fat_finger": bool(req.override_fat_finger),
                "client_id": owner_cid,
            }
            ok_p, msg_p, data_p = await self._proxy_peer_post(
                owner_cid, "/api/order/modify-batch", {"modifications": [item]}
            )
            if not ok_p:
                return False, msg_p or f"Peer clientId={owner_cid} modify failed.", None
            await self.sync_open_orders(item["symbol"])
            updated_st = next(
                (o for o in self.get_open_orders(item["symbol"]) if o.order_id == item["order_id"] and o.client_id == owner_cid),
                None,
            )
            if updated_st is None and isinstance(data_p.get("orders"), list) and data_p["orders"]:
                raw_o = data_p["orders"][0]
                if isinstance(raw_o, dict):
                    raw_o.pop("type", None)
                    updated_st = OrderState(**raw_o)
            if updated_st and self.on_order_event:
                self.on_order_event(updated_st)
            return True, f"proxied_to_client_{owner_cid}", updated_st

        spec = resolve_instrument(req.symbol)
        contract, spec = await self.qualify_contract(spec)
        # Mutate ib_async's tracked trade.order object directly in-place so ib_async
        # sends the update on the existing orderId AND reflects the new price/transmit immediately!
        o = trade.order
        otype = str(o.orderType).upper()
        o.transmit = True
        if req.new_qty is not None:
            o.totalQuantity = int(req.new_qty)

        def _valid_px(val: Any) -> Optional[float]:
            if val in (None, 0, 0.0, 1.7976931348623157e308):
                return None
            return float(val)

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
                    else (_valid_px(getattr(o, "lmtPrice", None)) or _valid_px(getattr(o, "auxPrice", None)) or self._last_prices.get(spec.symbol, spec.base_price))
                )
            )
            o.orderType = new_ot
            otype = new_ot
            if new_ot == "MKT":
                o.lmtPrice = 0.0
                o.auxPrice = 0.0
            elif new_ot == "LMT":
                o.lmtPrice = quantize_price(float(ref_px), spec.min_tick) if ref_px else 0.0
                o.auxPrice = 0.0
            elif new_ot == "STP":
                o.auxPrice = quantize_price(float(ref_px), spec.min_tick) if ref_px else 0.0
                o.lmtPrice = 0.0
            else:  # STP LMT
                stp_val = req.new_stop_price if req.new_stop_price is not None else ref_px
                lmt_val = req.new_price if req.new_price is not None else ref_px
                o.auxPrice = quantize_price(float(stp_val), spec.min_tick) if stp_val else 0.0
                o.lmtPrice = quantize_price(float(lmt_val), spec.min_tick) if lmt_val else 0.0
        elif otype == "STP":
            raw_stp = req.new_stop_price if req.new_stop_price is not None else (
                req.new_price if req.new_price is not None else getattr(o, "auxPrice", None)
            )
            if raw_stp is not None:
                o.auxPrice = quantize_price(float(raw_stp), spec.min_tick)
        elif otype == "STP LMT":
            raw_lmt = req.new_price if req.new_price is not None else getattr(o, "lmtPrice", None)
            raw_stp = req.new_stop_price if req.new_stop_price is not None else (
                req.new_price if req.new_price is not None else getattr(o, "auxPrice", None)
            )
            if raw_lmt is not None:
                o.lmtPrice = quantize_price(float(raw_lmt), spec.min_tick)
            if raw_stp is not None:
                o.auxPrice = quantize_price(float(raw_stp), spec.min_tick)
        else:
            raw_lmt = req.new_price if req.new_price is not None else getattr(o, "lmtPrice", None)
            if raw_lmt is not None:
                o.lmtPrice = quantize_price(float(raw_lmt), spec.min_tick)

        # Re-evaluate outsideRth AFTER any new_order_type change so futures stops & TP limits
        # are ALWAYS allowed outside RTH (e.g., when converting LMT -> STP or modifying SL/TP).
        eff_tif = str(getattr(o, "tif", "DAY") or "DAY").upper()
        is_stop_order = otype in ("STP", "STP LMT")
        is_tp_limit = (otype == "LMT") and (
            int(getattr(o, "parentId", 0) or 0) != 0
            or self._role_by_order_id.get(int(o.orderId), "").startswith("TP")
        )
        if spec.is_future and (is_stop_order or is_tp_limit):
            o.outsideRth = True
        elif (not spec.is_future) and is_tp_limit and eff_tif != "ERL":
            o.outsideRth = True
        elif eff_tif == "ERL":
            o.outsideRth = False
        else:
            o.outsideRth = bool(getattr(o, "outsideRth", self.risk.allow_outside_rth))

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

    async def cancel_order(self, order_id: int, client_id: Optional[int] = None) -> Tuple[bool, str]:
        if not self.connected:
            return False, "IBKR EXEC not connected."
        trade = self._find_open_trade(int(order_id), client_id=client_id)
        if trade is None:
            await self.sync_open_orders()
            trade = self._find_open_trade(int(order_id), client_id=client_id)
        if trade is None:
            return False, f"Order {order_id} not found."
        owner_cid = int(getattr(trade.order, "clientId", 0) or 0)
        own_cid = int(self.config.exec_client_id)
        if owner_cid != own_cid:
            raw_oid = int(getattr(trade.order, "orderId", 0) or order_id)
            ok_p, msg_p, _ = await self._proxy_peer_post(
                owner_cid, "/api/order/cancel", {"order_id": raw_oid, "client_id": owner_cid}
            )
            if not ok_p:
                return False, msg_p or f"Peer clientId={owner_cid} cancel failed."
            await self.sync_open_orders()
            return True, f"cancel_proxied_to_client_{owner_cid}"
        self.ib.cancelOrder(trade.order)
        return True, "cancel_sent"

    async def cancel_price_level(self, symbol: str, price: float) -> int:
        spec = resolve_instrument(symbol)
        qp = quantize_price(price, spec.min_tick)
        count = 0
        for t in list(self.ib.openTrades()):
            if canonical_symbol_from_ib_contract(t.contract) != spec.symbol:
                continue
            opx = t.order.auxPrice if t.order.orderType == "STP" else t.order.lmtPrice
            if opx is not None and abs(float(opx) - qp) < spec.min_tick * 0.5:
                oid = int(getattr(t.order, "orderId", 0) or getattr(t.order, "permId", 0) or 0)
                cid = int(getattr(t.order, "clientId", 0) or 0)
                ok, _ = await self.cancel_order(oid, client_id=cid)
                if ok:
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
            if canonical_symbol_from_ib_contract(t.contract) == symbol.upper():
                oid = int(getattr(t.order, "orderId", 0) or getattr(t.order, "permId", 0) or 0)
                cid = int(getattr(t.order, "clientId", 0) or 0)
                ok, _ = await self.cancel_order(oid, client_id=cid)
                if ok:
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
                    ok, _ = await self.cancel_order(o.order_id, client_id=o.client_id)
                    if ok:
                        cancelled += 1
                elif o.qty > rem:
                    ok, _, _ = await self.modify_order(
                        OrderModifyRequest(order_id=o.order_id, symbol=sym, new_qty=rem, client_id=o.client_id)
                    )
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
        be = quantize_price(pos.avg_cost, spec.min_tick)
        moved = 0
        abs_qty = abs(int(pos.qty))
        for o in self.get_open_orders(sym):
            if o.order_type in ("STP", "STP LMT") and o.action.upper() == exit_action:
                safe_qty = min(int(o.qty), abs_qty) if o.qty > abs_qty else None
                ok, _, _ = await self.modify_order(
                    OrderModifyRequest(
                        order_id=o.order_id,
                        symbol=sym,
                        new_stop_price=be,
                        new_qty=safe_qty,
                        client_id=o.client_id,
                    )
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
