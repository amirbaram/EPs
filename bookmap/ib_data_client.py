"""IBKR read-only Market Data client (`clientId=302`, `readonly=True`).

Features:
- 3-slot warm LRU `SubscriptionSlotManager` for L2 (`reqMktDepth`) & TBT (`reqTickByTickData`)
  with per-symbol 15-second cooldown protection.
- Asset-class-aware routing:
    * CME/COMEX/NYMEX Futures -> `isSmartDepth=False`, `numRows=10`, auto front-month resolution.
    * US Equities -> `exchange="SMART"`, `isSmartDepth=True`, `numRows=20` (or venue override).
- 1 TBT slot/symbol by default (`AllLast` for equities with `unreported` filtering, `Last` for futures);
  optional 2nd `BidAsk` TBT slot toggle.
- Instant historical backfill (`reqHistoricalTicksAsync` + `reqHistoricalDataAsync`).
- Startup permission diagnostics via `reqMktDepthExchangesAsync` & error code capture.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import datetime as dt
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import IBKRConfig, InstrumentSpec, canonical_symbol_from_ib_contract, resolve_instrument
from .protocol import BookLevel, TradeTick

logger = logging.getLogger("bookmap.ib_data")


class SubscriptionSlotManager:
    """Pure LRU slot tracker enforcing IBKR L2 (3), TBT (5), and 15s re-sub cooldown limits."""

    def __init__(
        self,
        max_depth_slots: int = 3,
        max_tbt_slots: int = 5,
        cooldown_sec: float = 15.0,
    ) -> None:
        self.max_depth_slots = int(max_depth_slots)
        self.max_tbt_slots = int(max_tbt_slots)
        self.cooldown_sec = float(cooldown_sec)
        # symbol -> tbt_slots_used
        self._active: "OrderedDict[str, int]" = OrderedDict()
        self._pinned: set[str] = set()
        self._last_cancel_ts: Dict[str, float] = {}

    def pin(self, symbol: str) -> None:
        if symbol:
            self._pinned.add(symbol.upper())

    def unpin(self, symbol: str) -> None:
        if symbol:
            self._pinned.discard(symbol.upper())

    def set_pinned(self, symbols: Any) -> None:
        self._pinned = {str(s).upper() for s in (symbols or []) if s}

    def pinned_symbols(self) -> List[str]:
        return sorted(self._pinned)

    @property
    def depth_used(self) -> int:
        return len(self._active)

    @property
    def tbt_used(self) -> int:
        return sum(self._active.values())

    def is_warm(self, symbol: str) -> bool:
        return symbol in self._active

    def cooldown_remaining(self, symbol: str, now: Optional[float] = None) -> float:
        t = now if now is not None else time.monotonic()
        last = self._last_cancel_ts.get(symbol)
        if last is None:
            return 0.0
        rem = self.cooldown_sec - (t - last)
        return max(0.0, rem)

    def acquire(
        self,
        symbol: str,
        tbt_slots_needed: int = 1,
        now: Optional[float] = None,
    ) -> Tuple[bool, List[str], str]:
        """Request slots for `symbol`. Returns `(is_new_sub, evicted_symbols, status_msg)`."""
        t = now if now is not None else time.monotonic()
        sym = symbol.upper()
        if sym in self._active:
            self._active.move_to_end(sym)
            return False, [], "warm_hit"

        evicted: List[str] = []
        # Evict oldest unpinned LRU entries until both depth and TBT budgets allow the new symbol
        while self._active and (
            self.depth_used >= self.max_depth_slots
            or self.tbt_used + tbt_slots_needed > self.max_tbt_slots
        ):
            evict_candidate = next((s for s in self._active.keys() if s not in self._pinned), None)
            if evict_candidate is None:
                return False, evicted, "all_slots_pinned"
            self._active.pop(evict_candidate)
            self._last_cancel_ts[evict_candidate] = t
            evicted.append(evict_candidate)

        rem = self.cooldown_remaining(sym, now=t)
        self._active[sym] = int(tbt_slots_needed)
        if rem > 0:
            return True, evicted, f"cooldown_wait:{rem:.1f}s"
        return True, evicted, "subscribed"

    def release(self, symbol: str, now: Optional[float] = None) -> bool:
        t = now if now is not None else time.monotonic()
        sym = symbol.upper()
        if sym in self._active:
            self._active.pop(sym)
            self._last_cancel_ts[sym] = t
            return True
        return False

    def clear(self) -> None:
        self._active.clear()
        self._last_cancel_ts.clear()

    def status(self) -> Dict[str, Any]:
        return {
            "depth_used": self.depth_used,
            "max_depth_slots": self.max_depth_slots,
            "tbt_used": self.tbt_used,
            "max_tbt_slots": self.max_tbt_slots,
            "warm_symbols": list(self._active.keys()),
            "pinned_symbols": self.pinned_symbols(),
        }


class IBDataClient:
    """Async IBKR market-data-only client (`readonly=True`, `clientId=302`)."""

    def __init__(
        self,
        config: IBKRConfig,
        on_l2: Optional[Callable[[str, List[BookLevel], List[BookLevel], int], None]] = None,
        on_trade: Optional[Callable[[TradeTick], None]] = None,
        on_quote: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        on_diagnostic: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.config = config
        self.on_l2 = on_l2
        self.on_trade = on_trade
        self.on_quote = on_quote
        self.on_diagnostic = on_diagnostic

        self.ib: Any = None
        self.connected: bool = False
        self.last_error: str = ""
        self.diagnostics: List[Dict[str, Any]] = []
        self.depth_exchanges: List[str] = []

        self.slots = SubscriptionSlotManager(
            max_depth_slots=config.max_depth_slots,
            max_tbt_slots=config.max_tbt_slots,
            cooldown_sec=config.tbt_resub_cooldown_sec,
        )
        self._contract_cache: Dict[str, Any] = {}
        self._depth_tickers: Dict[str, Any] = {}
        self._tbt_tickers: Dict[str, List[Tuple[Any, str]]] = {}
        self._l1_tickers: Dict[str, Any] = {}
        self._depth_handlers: Dict[str, Callable] = {}
        self._tbt_handlers: Dict[str, List[Tuple[Any, Callable]]] = {}
        self._l1_handlers: Dict[str, Callable] = {}

    def _push_diag(self, level: str, code: int, message: str, symbol: str = "") -> None:
        rec = {
            "ts_ns": time.time_ns(),
            "level": level,
            "code": int(code),
            "symbol": symbol,
            "message": str(message),
        }
        self.diagnostics.append(rec)
        if len(self.diagnostics) > 100:
            self.diagnostics = self.diagnostics[-100:]
        if self.on_diagnostic:
            self.on_diagnostic(rec)

    async def connect(self) -> Tuple[bool, str]:
        if self.connected and self.ib and self.ib.isConnected():
            return True, "already_connected"
        try:
            from ib_async import IB
        except ImportError as exc:
            msg = f"ib_async unavailable: {exc}"
            self.last_error = msg
            return False, msg

        port = self.config.resolve_port()
        self.ib = IB()
        self.ib.errorEvent += self._on_ib_error
        self.ib.disconnectedEvent += self._on_disconnected
        try:
            await self.ib.connectAsync(
                self.config.host,
                port,
                clientId=self.config.data_client_id,
                timeout=self.config.connect_timeout_sec,
                readonly=True,
            )
            self.connected = bool(self.ib.isConnected())
            if self.connected:
                self.last_error = ""
                try:
                    exchs = await self.ib.reqMktDepthExchangesAsync()
                    self.depth_exchanges = sorted(
                        {getattr(e, "exchange", "") for e in exchs if getattr(e, "exchange", "")}
                    )
                except Exception:
                    pass
                self._push_diag("info", 0, f"DATA connected (readonly) {self.config.host}:{port} cid={self.config.data_client_id}")
                return True, f"connected:{port}"
            return False, "connect_failed"
        except Exception as exc:
            self.connected = False
            self.last_error = str(exc)
            self._push_diag("error", -1, f"DATA connect error on port {port}: {exc}")
            return False, str(exc)

    def _on_disconnected(self) -> None:
        self.connected = False
        self._contract_cache.clear()
        self._depth_tickers.clear()
        self._tbt_tickers.clear()
        self._l1_tickers.clear()
        self._depth_handlers.clear()
        self._tbt_handlers.clear()
        self._l1_handlers.clear()
        self.slots.clear()
        self._push_diag("warn", 0, "DATA client disconnected")

    def _on_ib_error(self, reqId: int, errorCode: int, errorString: str, contract: Any = None) -> None:
        sym = canonical_symbol_from_ib_contract(contract) if contract else ""
        # Highlight key L2 / TBT permission & limit errors for the UI health drawer
        # Code 2152 is informational venue capability detail (SMART always lists unsubscribed venues).
        if errorCode in (309, 354, 10090, 10167, 10197, 420):
            self._push_diag("warn", errorCode, errorString, sym)
        elif errorCode >= 2000:
            self._push_diag("info", errorCode, errorString, sym)
        else:
            self._push_diag("error", errorCode, errorString, sym)

    async def disconnect(self) -> None:
        if not self.ib:
            return
        try:
            for sym in list(self._depth_tickers.keys()):
                self._cancel_symbol_internal(sym)
            if self.ib.isConnected():
                self.ib.disconnect()
        except Exception:
            pass
        self._on_disconnected()

    async def qualify_contract(self, spec: InstrumentSpec) -> Tuple[Any, InstrumentSpec]:
        key = f"{spec.symbol}:{spec.sec_type}:{spec.exchange}"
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
            # Pick nearest active unexpired front-month contract
            today_str = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")
            active = [
                d for d in details
                if getattr(d.contract, "lastTradeDateOrContractMonth", "99999999") >= today_str
            ]
            active.sort(key=lambda d: getattr(d.contract, "lastTradeDateOrContractMonth", "99999999"))
            chosen = active[0] if active else details[0]
            contract = chosen.contract
            min_tick = float(getattr(chosen, "minTick", spec.min_tick) or spec.min_tick)
            mult = float(getattr(contract, "multiplier", spec.multiplier) or spec.multiplier)
            updated_spec = InstrumentSpec(
                **{
                    **spec.__dict__,
                    "min_tick": min_tick,
                    "multiplier": mult,
                    "is_smart_depth": False,
                }
            )
        else:
            contract = Stock(spec.symbol, spec.exchange, spec.currency)
            qualified = await self.ib.qualifyContractsAsync(contract)
            if not qualified:
                raise RuntimeError(f"Could not qualify equity contract {spec.symbol}")
            contract = qualified[0]
            updated_spec = spec

        self._contract_cache[key] = (contract, updated_spec)
        return contract, updated_spec

    def _cancel_symbol_internal(self, symbol: str) -> None:
        dticker = self._depth_tickers.pop(symbol, None)
        dhandler = self._depth_handlers.pop(symbol, None)
        if dticker is not None:
            if dhandler is not None:
                try:
                    dticker.updateEvent -= dhandler
                except Exception:
                    pass
            try:
                if self.ib and self.ib.isConnected():
                    self.ib.cancelMktDepth(dticker.contract, isSmartDepth=getattr(dticker, "_bm_smart", False))
            except Exception:
                pass

        for tkr, ttype in self._tbt_tickers.pop(symbol, []):
            try:
                if self.ib and self.ib.isConnected():
                    self.ib.cancelTickByTickData(tkr.contract, ttype)
            except Exception:
                pass
        for tkr, h in self._tbt_handlers.pop(symbol, []):
            try:
                tkr.updateEvent -= h
            except Exception:
                pass

        l1t = self._l1_tickers.pop(symbol, None)
        l1h = self._l1_handlers.pop(symbol, None)
        if l1t is not None:
            if l1h is not None:
                try:
                    l1t.updateEvent -= l1h
                except Exception:
                    pass
            try:
                if self.ib and self.ib.isConnected():
                    self.ib.cancelMktData(l1t.contract)
            except Exception:
                pass

    async def subscribe_symbol(self, symbol: str) -> Tuple[bool, str, Optional[InstrumentSpec]]:
        if not self.connected or not self.ib or not self.ib.isConnected():
            return False, "ib_data_not_connected", None

        spec = resolve_instrument(
            symbol,
            venue_override=self.config.equity_venue_override or None,
            equity_depth_rows=self.config.equity_depth_rows,
        )
        tbt_needed = 2 if (self.config.use_extra_bidask_tbt and not spec.is_future) else 1
        is_new, evicted, slot_msg = self.slots.acquire(spec.symbol, tbt_slots_needed=tbt_needed)

        for old_sym in evicted:
            self._cancel_symbol_internal(old_sym)

        if slot_msg == "all_slots_pinned":
            pinned_str = ", ".join(self.slots.pinned_symbols())
            return (
                False,
                f"All {self.slots.max_depth_slots} IBKR L2 slots are pinned by active recording ({pinned_str}). Stop recording first to open another live symbol.",
                spec,
            )

        if not is_new:
            return True, "warm_hit", spec

        if slot_msg.startswith("cooldown_wait:"):
            wait_s = float(slot_msg.split(":")[1].rstrip("s"))
            if wait_s > 0:
                await asyncio.sleep(min(wait_s, 15.0))

        contract, resolved_spec = await self.qualify_contract(spec)

        # Level 2 Market Depth (CME/COMEX/NYMEX: isSmartDepth=False, numRows=10; SMART Equities: isSmartDepth=True, numRows=20)
        depth_ticker = self.ib.reqMktDepth(
            contract,
            numRows=resolved_spec.num_rows,
            isSmartDepth=resolved_spec.is_smart_depth,
            mktDepthOptions=[],
        )
        depth_ticker._bm_smart = resolved_spec.is_smart_depth  # type: ignore[attr-defined]

        def _on_depth(tkr: Any, _sym: str = resolved_spec.symbol) -> None:
            ts_ns = time.time_ns()
            bids = [BookLevel(price=float(r.price), size=float(r.size)) for r in (tkr.domBids or []) if r.price > 0 and r.size > 0]
            asks = [BookLevel(price=float(r.price), size=float(r.size)) for r in (tkr.domAsks or []) if r.price > 0 and r.size > 0]
            if self.on_l2:
                self.on_l2(_sym, bids, asks, ts_ns)

        depth_ticker.updateEvent += _on_depth
        self._depth_tickers[resolved_spec.symbol] = depth_ticker
        self._depth_handlers[resolved_spec.symbol] = _on_depth
        if depth_ticker.domBids or depth_ticker.domAsks:
            _on_depth(depth_ticker)

        # L1 fallback BBO (1 of 100 L1 lines) so thin/weekend books still display live BBO immediately
        l1_ticker = self.ib.reqMktData(contract, "", False, False)

        def _on_l1(tkr: Any, _sym: str = resolved_spec.symbol, _dtkr: Any = depth_ticker) -> None:
            if _dtkr.domBids or _dtkr.domAsks:
                return
            bid = float(getattr(tkr, "bid", 0.0) or 0.0)
            ask = float(getattr(tkr, "ask", 0.0) or 0.0)
            if bid > 0 and ask > 0 and bid <= ask and self.on_l2:
                bsz = max(float(getattr(tkr, "bidSize", 1.0) or 1.0), 1.0)
                asz = max(float(getattr(tkr, "askSize", 1.0) or 1.0), 1.0)
                self.on_l2(
                    _sym,
                    [BookLevel(price=bid, size=bsz)],
                    [BookLevel(price=ask, size=asz)],
                    time.time_ns(),
                )

        l1_ticker.updateEvent += _on_l1
        self._l1_tickers[resolved_spec.symbol] = l1_ticker
        self._l1_handlers[resolved_spec.symbol] = _on_l1

        # Tick-by-Tick Trades (1 slot by default; AllLast for Equities with unreported filter, Last for Futures)
        tick_type = "Last" if resolved_spec.is_future else "AllLast"
        tbt_ticker = self.ib.reqTickByTickData(contract, tick_type, numberOfTicks=0, ignoreSize=False)
        tbt_list: List[Tuple[Any, str]] = [(tbt_ticker, tick_type)]
        tbt_handlers: List[Tuple[Any, Callable]] = []

        def _on_tbt(tkr: Any, _sym: str = resolved_spec.symbol) -> None:
            for t in (tkr.tickByTicks or []):
                unrep = bool(getattr(getattr(t, "tickAttribLast", None), "unreported", False))
                ts = getattr(t, "time", None)
                ts_ns = int(ts.timestamp() * 1e9) if hasattr(ts, "timestamp") else time.time_ns()
                px = float(getattr(t, "price", 0.0) or 0.0)
                sz = float(getattr(t, "size", 0.0) or 0.0)
                if px > 0 and sz > 0 and self.on_trade:
                    self.on_trade(
                        TradeTick(
                            ts_ns=ts_ns,
                            symbol=_sym,
                            source="ibkr",
                            price=px,
                            size=sz,
                            side="unknown",  # Classified via live L2 BBO in OrderBookState
                            unreported=unrep,
                            exchange=str(getattr(t, "exchange", "") or ""),
                        )
                    )

        tbt_ticker.updateEvent += _on_tbt
        tbt_handlers.append((tbt_ticker, _on_tbt))

        if tbt_needed >= 2:
            ba_ticker = self.ib.reqTickByTickData(contract, "BidAsk", numberOfTicks=0, ignoreSize=True)
            tbt_list.append((ba_ticker, "BidAsk"))

        self._tbt_tickers[resolved_spec.symbol] = tbt_list
        self._tbt_handlers[resolved_spec.symbol] = tbt_handlers

        return True, "subscribed", resolved_spec

    async def backfill_symbol(self, symbol: str) -> Dict[str, Any]:
        """Instant backfill using recent historical ticks + 1m/1h/1Y daily bars."""
        out: Dict[str, Any] = {"ticks": [], "levels": {}, "bars_5m": [], "bars_1h": [], "bars_1d": []}
        if not self.connected or not self.ib or not self.ib.isConnected():
            return out
        spec = resolve_instrument(
            symbol,
            venue_override=self.config.equity_venue_override or None,
            equity_depth_rows=self.config.equity_depth_rows,
        )
        try:
            contract, _ = await self.qualify_contract(spec)
            end_dt = dt.datetime.now(dt.timezone.utc)
            ticks = await self.ib.reqHistoricalTicksAsync(
                contract,
                startDateTime="",
                endDateTime=end_dt,
                numberOfTicks=1000,
                whatToShow="TRADES",
                useRth=False,
                ignoreSize=False,
            )
            if not ticks:
                ticks = await self.ib.reqHistoricalTicksAsync(
                    contract,
                    startDateTime="",
                    endDateTime=end_dt,
                    numberOfTicks=500,
                    whatToShow="MIDPOINT",
                    useRth=False,
                    ignoreSize=False,
                )
            for t in ticks or []:
                unrep = bool(getattr(getattr(t, "tickAttribLast", None), "unreported", False))
                ts = getattr(t, "time", None)
                ts_ns = int(ts.timestamp() * 1e9) if hasattr(ts, "timestamp") else time.time_ns()
                px = float(getattr(t, "price", 0.0) or 0.0)
                sz = float(getattr(t, "size", 1.0) or 1.0)
                if px > 0 and sz > 0 and not unrep:
                    out["ticks"].append(
                        TradeTick(ts_ns=ts_ns, symbol=spec.symbol, source="ibkr_hist", price=px, size=sz, side="unknown")
                    )

            # 1Y daily bars so BOTH Equities and Futures (NQ/MNQ/ES/MBT) compute D1 MAs & Drendel Gaps
            bars = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime="",
                durationStr="1 Y",
                barSizeSetting="1 day",
                whatToShow="TRADES",
                useRTH=not spec.is_future,
                formatDate=1,
            )
            if bars and len(bars) >= 2:
                prev = bars[-2]
                out["levels"]["PDH"] = round(float(prev.high), spec.price_decimals)
                out["levels"]["PDL"] = round(float(prev.low), spec.price_decimals)
                out["levels"]["PDC"] = round(float(prev.close), spec.price_decimals)
                d_closes: List[float] = []
                for b in bars:
                    b_dt = b.date
                    if isinstance(b_dt, dt.datetime):
                        ts_s = int(b_dt.timestamp())
                    elif isinstance(b_dt, dt.date):
                        ts_s = int(dt.datetime(b_dt.year, b_dt.month, b_dt.day, tzinfo=dt.timezone.utc).timestamp())
                    else:
                        ts_s = int(time.time())
                    cl = float(getattr(b, "close", 0.0) or 0.0)
                    d_closes.append(cl)
                    out["bars_1d"].append({
                        "time": ts_s,
                        "open": float(getattr(b, "open", 0.0) or 0.0),
                        "high": float(getattr(b, "high", 0.0) or 0.0),
                        "low": float(getattr(b, "low", 0.0) or 0.0),
                        "close": cl,
                        "volume": float(getattr(b, "volume", 0.0) or 0.0),
                    })
                try:
                    import pandas as pd
                    cs = pd.Series(d_closes)
                    if len(cs) >= 10:
                        out["levels"]["EMA10"] = round(float(cs.ewm(span=10, adjust=False).mean().iloc[-1]), spec.price_decimals)
                    if len(cs) >= 20:
                        out["levels"]["EMA20"] = round(float(cs.ewm(span=20, adjust=False).mean().iloc[-1]), spec.price_decimals)
                    if len(cs) >= 50:
                        out["levels"]["SMA50"] = round(float(cs.rolling(50).mean().iloc[-1]), spec.price_decimals)
                    if len(cs) >= 200:
                        out["levels"]["SMA200"] = round(float(cs.rolling(200).mean().iloc[-1]), spec.price_decimals)
                except Exception:
                    pass
                try:
                    from live_charts.bar_cache import save_bars_parquet
                    save_bars_parquet(spec.symbol, "1D", out["bars_1d"])
                except Exception:
                    pass
            # 1-hour bars backfill for auto 1H MA zones (equities & futures)
            try:
                hbars = await self.ib.reqHistoricalDataAsync(
                    contract,
                    endDateTime="",
                    durationStr="5 D",
                    barSizeSetting="1 hour",
                    whatToShow="TRADES",
                    useRTH=False,
                    formatDate=1,
                )
                for b in (hbars or []):
                    ts_s = int(b.date.timestamp()) if hasattr(b.date, "timestamp") else int(time.time())
                    out["bars_1h"].append({
                        "time": ts_s,
                        "open": float(getattr(b, "open", 0.0) or 0.0),
                        "high": float(getattr(b, "high", 0.0) or 0.0),
                        "low": float(getattr(b, "low", 0.0) or 0.0),
                        "close": float(getattr(b, "close", 0.0) or 0.0),
                        "volume": float(getattr(b, "volume", 0.0) or 0.0),
                    })
                if out["bars_1h"]:
                    try:
                        from live_charts.bar_cache import save_bars_parquet
                        save_bars_parquet(spec.symbol, "1h", out["bars_1h"])
                    except Exception:
                        pass
            except Exception as h_exc:
                self._push_diag("info", -1, f"1H bars backfill skipped for {symbol}: {h_exc}", symbol)
            # 5-min bars backfill for live 5m/15m EMA20 zones (futures & equities) + PMH/PML (equities)
            try:
                bars_5m = await self.ib.reqHistoricalDataAsync(
                    contract,
                    endDateTime="",
                    durationStr="2 D",
                    barSizeSetting="5 mins",
                    whatToShow="TRADES",
                    useRTH=False,
                    formatDate=1,
                )
                for b in (bars_5m or []):
                    ts_s = int(b.date.timestamp()) if hasattr(b.date, "timestamp") else int(time.time())
                    out["bars_5m"].append({
                        "time": ts_s,
                        "open": float(getattr(b, "open", 0.0) or 0.0),
                        "high": float(getattr(b, "high", 0.0) or 0.0),
                        "low": float(getattr(b, "low", 0.0) or 0.0),
                        "close": float(getattr(b, "close", 0.0) or 0.0),
                        "volume": float(getattr(b, "volume", 0.0) or 0.0),
                    })
                if out["bars_5m"]:
                    try:
                        from live_charts.bar_cache import save_bars_parquet
                        save_bars_parquet(spec.symbol, "5m", out["bars_5m"])
                    except Exception:
                        pass
                if not spec.is_future and bars_5m:
                    from zoneinfo import ZoneInfo

                    et = ZoneInfo("America/New_York")

                    def _to_et(d: Any) -> dt.datetime:
                        if isinstance(d, dt.datetime):
                            return d.astimezone(et) if d.tzinfo else d.replace(tzinfo=dt.timezone.utc).astimezone(et)
                        return dt.datetime.now(et)

                    et_rows = [(_to_et(b.date), b) for b in bars_5m]
                    latest_date = max(ts.date() for ts, _ in et_rows)
                    session_pm = [
                        b for ts, b in et_rows
                        if ts.date() == latest_date and (4, 0) <= (ts.hour, ts.minute) < (9, 30)
                    ]
                    if session_pm:
                        out["levels"]["PMH"] = round(max(float(b.high) for b in session_pm), spec.price_decimals)
                        out["levels"]["PML"] = round(min(float(b.low) for b in session_pm), spec.price_decimals)
            except Exception as m5_exc:
                self._push_diag("info", -1, f"5m bars backfill skipped for {symbol}: {m5_exc}", symbol)
            if not out["ticks"]:
                mbars = await self.ib.reqHistoricalDataAsync(
                    contract,
                    endDateTime="",
                    durationStr="1 D",
                    barSizeSetting="1 min",
                    whatToShow="TRADES",
                    useRTH=False,
                    formatDate=1,
                )
                for b in (mbars or [])[-120:]:
                    ts_ns = int(b.date.timestamp() * 1e9) if hasattr(b.date, "timestamp") else time.time_ns()
                    px = float(getattr(b, "close", 0.0) or 0.0)
                    vol = max(float(getattr(b, "volume", 1.0) or 1.0), 1.0)
                    if px > 0:
                        out["ticks"].append(
                            TradeTick(ts_ns=ts_ns, symbol=spec.symbol, source="ibkr_hist", price=px, size=vol, side="unknown")
                        )
        except Exception as exc:
            self._push_diag("warn", -1, f"Backfill warning for {symbol}: {exc}", symbol)
        return out

    def status(self) -> Dict[str, Any]:
        return {
            "connected": self.connected,
            "host": self.config.host,
            "port": self.config.resolve_port(),
            "target": self.config.target,
            "client_id": self.config.data_client_id,
            "readonly": True,
            "last_error": self.last_error,
            "depth_exchanges_count": len(self.depth_exchanges),
            "slots": self.slots.status(),
            "diagnostics": self.diagnostics[-15:],
        }
