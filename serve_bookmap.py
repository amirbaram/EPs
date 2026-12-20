#!/usr/bin/env python3
"""serve_bookmap.py — Bookmap Order-Flow, DOM Visualization & IBKR Execution Studio (Port 8798).

Architecture:
- Default mode: Paper + Replay/Sim (works 100% offline with realistic synthetic flow,
  Parquet session replay, and full Sim Matching Engine sharing PreTradeRiskGuard).
- Dual-client IBKR support (Gateway 4002/4001 & TWS 7497/7496):
    * EXEC client (clientId=301, readonly=False) — orders, fills, positions, P&L.
    * DATA client (clientId=302, readonly=True)  — 3-slot warm LRU L2/TBT & backfill.
- Optional TOS / Charles Schwab Streamer WebSocket adapter (data-only) for Hybrid Mode:
  offloads Equity L2/Tape/L1 watchlists to Schwab while ALL executions stay strictly on IBKR.
- Broker-agnostic WebSocket `/ws/stream` pushing coalesced 50ms market/DOM/heatmap/OFI frames
  plus immediate un-coalesced order/fill/position/detector frames.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time
import uuid
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from bookmap.book_state import OrderBookState
from bookmap.config import (
    IBKRConfig,
    IBKR_PORT_PRESETS,
    RiskConfig,
    SchwabConfig,
    compute_risk_qty,
    execution_symbol_choices,
    quantize_price,
    resolve_instrument,
)
from bookmap.detectors import MicrostructureEngine
from bookmap.eps_levels import load_eps_structural_levels, load_watchlists
from bookmap.ib_data_client import IBDataClient
from bookmap.ib_exec_client import IBExecClient
from bookmap.protocol import (
    BookLevel,
    BracketRequest,
    DetectorEvent,
    OrderModifyRequest,
    OrderState,
    PositionState,
    StagedBracket,
    TradeTick,
)
from bookmap.recorder import SessionRecorder
from bookmap.replay_engine import (
    ParquetReplayFeed,
    SimExecutionEngine,
    SyntheticFeedGenerator,
)
from bookmap.schwab_data_client import FeedRouter, SchwabDataClient

logger = logging.getLogger("serve_bookmap")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "bookmap" / "static"


# --- Pydantic Request Schemas ---
class ConnectRequest(BaseModel):
    mode: str = "replay"  # replay | ibkr | hybrid
    ibkr_target: str = "gateway_paper"  # gateway_paper | tws_paper | gateway_live | tws_live
    ibkr_host: str = "127.0.0.1"
    ibkr_port: Optional[int] = None
    data_routing_mode: str = "auto_hybrid"  # auto_hybrid | ibkr_only | schwab_equities | replay
    connect_schwab: bool = False
    equity_venue_override: str = ""
    use_extra_bidask_tbt: bool = False


class SymbolSelectRequest(BaseModel):
    symbol: str
    group_ticks: Optional[int] = None
    exec_symbol: Optional[str] = None


class ExecSymbolSelectRequest(BaseModel):
    exec_symbol: str


class ReplayControlRequest(BaseModel):
    action: str  # play | pause | speed | synthetic | load_parquet | record_start | record_stop | reset_session
    speed: Optional[float] = None
    path: Optional[str] = None
    seek: Optional[float] = None


class RiskUpdateRequest(BaseModel):
    max_order_qty: Optional[int] = None
    max_futures_qty: Optional[int] = None
    max_micro_futures_qty: Optional[int] = None
    max_notional_usd: Optional[float] = None
    max_daily_loss_usd: Optional[float] = None
    fat_finger_ticks: Optional[int] = None
    fat_finger_equity_pct: Optional[float] = None
    override_fat_finger: Optional[bool] = None
    default_risk_dollars: Optional[float] = None
    default_fixed_qty: Optional[int] = None
    sizing_mode: Optional[str] = None
    default_stop_ticks: Optional[int] = None
    default_equity_stop_ticks: Optional[int] = None
    default_tp1_r: Optional[float] = None
    default_tp2_r: Optional[float] = None
    default_tif: Optional[str] = None
    equity_overnight_routing: Optional[bool] = None
    split_bracket: Optional[bool] = None
    auto_breakeven_on_tp1: Optional[bool] = None
    adaptive_mode: Optional[str] = None
    reverse_unlocked: Optional[bool] = None
    allow_outside_rth: Optional[bool] = None


class ArmLiveRequest(BaseModel):
    armed: bool
    confirmation: str = ""


class PlaceOrderBody(BaseModel):
    symbol: Optional[str] = None
    action: str
    order_type: str = "LMT"
    qty: Optional[int] = None
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    tif: Optional[str] = None
    adaptive: Optional[str] = None
    override_fat_finger: bool = False


class PlaceBracketBody(BaseModel):
    symbol: Optional[str] = None
    action: str
    qty: Optional[int] = None
    entry_type: str = "LMT"
    entry_price: Optional[float] = None
    stop_price: float
    tp1_price: Optional[float] = None
    tp2_price: Optional[float] = None
    split_bracket: Optional[bool] = None
    tif: Optional[str] = None
    adaptive: Optional[str] = None
    override_fat_finger: bool = False


class ModifyOrderBody(BaseModel):
    order_id: int
    symbol: Optional[str] = None
    new_price: Optional[float] = None
    new_stop_price: Optional[float] = None
    new_qty: Optional[int] = None
    override_fat_finger: bool = False


class ModifyBatchBody(BaseModel):
    modifications: List[ModifyOrderBody]


class CancelOrderBody(BaseModel):
    order_id: int


class CancelLevelBody(BaseModel):
    symbol: Optional[str] = None
    price: float


class ActionBody(BaseModel):
    symbol: Optional[str] = None
    action: str  # join_bid | join_ask | lift_ask | hit_bid | breakeven | scale_50 | reverse | cancel_all | flatten
    qty: Optional[int] = None
    attach_bracket: bool = False


class StageFromEventBody(BaseModel):
    event_id: str


class BookmapRuntime:
    """Owns all live engines, state, replay loops, and WebSocket fan-out."""

    def __init__(self) -> None:
        self.ibkr_cfg = IBKRConfig()
        self.schwab_cfg = SchwabConfig()
        self.risk_cfg = RiskConfig()

        self.active_symbol: str = "MNQ"
        self.exec_symbol: str = "MNQ"
        self.group_ticks: int = 1
        self.app_mode: str = "replay"  # replay | ibkr | hybrid
        self.started_ts: float = time.time()

        self.books: Dict[str, OrderBookState] = {}
        self.detectors = MicrostructureEngine(cooldown_sec=8.0, max_events=200)
        self.recorder = SessionRecorder()
        self.l1_quotes: Dict[str, Dict[str, Any]] = {}
        self.staged_brackets: Dict[str, StagedBracket] = {}

        # WebSocket clients & un-coalesced immediate event queue
        self.ws_clients: Set[WebSocket] = set()
        self._immediate_queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=2000)
        self._pending_trades: List[Dict[str, Any]] = []
        self._dirty_l2: bool = False
        self._last_broadcast_ns: int = 0

        # Engines
        self.sim_exec = SimExecutionEngine(
            risk=self.risk_cfg,
            on_order_event=self._on_order_event,
            on_position_event=self._on_position_event,
        )
        self.ib_exec = IBExecClient(
            config=self.ibkr_cfg,
            risk=self.risk_cfg,
            on_order_event=self._on_order_event,
            on_position_event=self._on_position_event,
            on_error=self._on_exec_error,
        )
        self.ib_data = IBDataClient(
            config=self.ibkr_cfg,
            on_l2=self._on_ib_l2,
            on_trade=self._on_trade,
            on_diagnostic=self._on_diagnostic,
        )
        self.schwab_data = SchwabDataClient(
            config=self.schwab_cfg,
            on_l2=self._on_schwab_l2,
            on_trade=self._on_trade,
            on_quote=self._on_quote,
        )

        # Replay state
        self.replay_playing: bool = True
        self.replay_speed: float = 1.0
        self.parquet_feed: Optional[ParquetReplayFeed] = None
        self.synthetic_gens: Dict[str, SyntheticFeedGenerator] = {}

        # Background tasks
        self._tasks: List[asyncio.Task] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Pre-seed active book & warm history so the UI opens immediately alive
        self._ensure_book(self.active_symbol)
        self._preseed_synthetic(self.active_symbol, steps=180)

    def _ensure_book(self, symbol: str) -> OrderBookState:
        sym = symbol.upper().lstrip("/")
        if sym not in self.books:
            spec = resolve_instrument(sym, venue_override=self.ibkr_cfg.equity_venue_override or None)
            book = OrderBookState(spec)
            book.structural_levels = load_eps_structural_levels(sym)
            self.books[sym] = book
        return self.books[sym]

    def _mirror_exec_market(self, source_sym: str, last_price: float, bid: float, ask: float) -> None:
        if source_sym == self.active_symbol and self.exec_symbol != self.active_symbol and last_price > 0:
            self.sim_exec.update_market(self.exec_symbol, last_price, bid, ask)
            self.ib_exec.update_market_ref(self.exec_symbol, last_price, bid, ask)

    def set_exec_symbol(self, sym: str) -> str:
        clean = str(sym or self.active_symbol).strip().upper().lstrip("/")
        resolve_instrument(clean)
        self.exec_symbol = clean
        book = self._ensure_book(self.active_symbol)
        if book.last_price > 0:
            self._mirror_exec_market(self.active_symbol, book.last_price, book.best_bid, book.best_ask)
        return self.exec_symbol

    def _preseed_synthetic(self, symbol: str, steps: int = 180) -> None:
        book = self._ensure_book(symbol)
        gen = self.synthetic_gens.setdefault(symbol, SyntheticFeedGenerator(book.spec, seed=42))
        now_ns = time.time_ns()
        start_ns = now_ns - steps * 250_000_000
        for i in range(steps):
            ts_ns = start_ns + i * 250_000_000
            bids, asks, trades = gen.next_step(ts_ns=ts_ns)
            snap = book.apply_l2_snapshot(bids, asks, ts_ns=ts_ns, source="synthetic", record_history=True)
            self.detectors.on_l2_snapshot(book, snap)
            for tr in trades:
                res = book.apply_trade(tr.price, tr.size, ts_ns=tr.ts_ns, side=tr.side, source="synthetic")
                self.detectors.on_trade(book, res)
        self.sim_exec.update_market(symbol, book.last_price, book.best_bid, book.best_ask)
        self._mirror_exec_market(symbol, book.last_price, book.best_bid, book.best_ask)
        self._dirty_l2 = True

    def _enqueue_immediate(self, payload: Dict[str, Any]) -> None:
        try:
            self._immediate_queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def _on_order_event(self, order: OrderState) -> None:
        self._enqueue_immediate(order.to_dict())

    def _on_position_event(self, pos: PositionState) -> None:
        self._enqueue_immediate(pos.to_dict())

    def _on_diagnostic(self, diag: Dict[str, Any]) -> None:
        self._enqueue_immediate({"type": "diagnostic", **diag})

    def _on_exec_error(self, diag: Dict[str, Any]) -> None:
        self._enqueue_immediate({
            "type": "diagnostic",
            **diag,
            "message": f"EXEC: {diag.get('message', '')}",
        })

    def _on_quote(self, quote: Dict[str, Any]) -> None:
        sym = quote.get("symbol", "")
        if sym:
            existing = self.l1_quotes.get(sym, {})
            existing.update(quote)
            self.l1_quotes[sym] = existing

    def _on_ib_l2(self, symbol: str, bids: List[BookLevel], asks: List[BookLevel], ts_ns: int) -> None:
        self._handle_l2(symbol, bids, asks, ts_ns, "ibkr")

    def _on_schwab_l2(self, symbol: str, bids: List[BookLevel], asks: List[BookLevel], ts_ns: int, source: str) -> None:
        self._handle_l2(symbol, bids, asks, ts_ns, source)

    def _handle_l2(self, symbol: str, bids: List[BookLevel], asks: List[BookLevel], ts_ns: int, source: str) -> None:
        book = self._ensure_book(symbol)
        snap = book.apply_l2_snapshot(bids, asks, ts_ns=ts_ns, source=source, record_history=True)
        self.recorder.record_l2(snap)
        events = self.detectors.on_l2_snapshot(book, snap)
        for ev in events:
            if symbol == self.active_symbol:
                self._enqueue_immediate(ev.to_dict())
        self.ib_exec.update_market_ref(symbol, book.last_price, book.best_bid, book.best_ask)
        self._mirror_exec_market(symbol, book.last_price, book.best_bid, book.best_ask)
        if symbol == self.active_symbol:
            self._dirty_l2 = True

    def _on_trade(self, tick: TradeTick) -> None:
        book = self._ensure_book(tick.symbol)
        classified = book.apply_trade(
            price=tick.price,
            size=tick.size,
            ts_ns=tick.ts_ns,
            side=tick.side if tick.side in ("buy", "sell") else None,
            unreported=tick.unreported,
            source=tick.source,
            exchange=tick.exchange,
        )
        self.recorder.record_trade(classified)
        if not classified.unreported:
            self.sim_exec.update_market(tick.symbol, classified.price, book.best_bid, book.best_ask)
            self.ib_exec.update_market_ref(tick.symbol, classified.price, book.best_bid, book.best_ask)
            self._mirror_exec_market(tick.symbol, classified.price, book.best_bid, book.best_ask)
            events = self.detectors.on_trade(book, classified)
            for ev in events:
                if tick.symbol == self.active_symbol:
                    self._enqueue_immediate(ev.to_dict())
            if tick.symbol == self.active_symbol:
                self._pending_trades.append(classified.to_dict())
                if len(self._pending_trades) > 250:
                    self._pending_trades = self._pending_trades[-250:]

    def active_exec_target(self) -> str:
        return FeedRouter.select_exec_target(self.ib_exec.connected)

    def active_data_source(self, symbol: Optional[str] = None) -> str:
        sym = (symbol or self.active_symbol).upper()
        spec = resolve_instrument(sym, venue_override=self.ibkr_cfg.equity_venue_override or None)
        return FeedRouter.select_data_source(
            spec=spec,
            routing_mode="replay" if self.app_mode == "replay" else self.schwab_cfg.data_routing_mode,
            ibkr_connected=self.ib_data.connected,
            schwab_connected=self.schwab_data.connected,
        )

    async def start_background_tasks(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._tasks = [
            asyncio.create_task(self._feed_loop()),
            asyncio.create_task(self._broadcast_loop()),
            asyncio.create_task(self._tws_sync_loop()),
        ]

    async def _tws_sync_loop(self) -> None:
        """Reconciles external TWS cancellations/modifications into Bookmap every ~10 seconds."""
        last_sig: Optional[tuple] = None
        while True:
            try:
                if self.ib_exec.connected:
                    orders = await self.ib_exec.sync_open_orders(self.exec_symbol)
                    positions = self.ib_exec.get_all_positions()
                    sig = (
                        self.exec_symbol,
                        tuple(
                            (o.order_id, o.status, o.limit_price, o.stop_price, o.qty)
                            for o in sorted(orders, key=lambda x: x.order_id)
                        ),
                        tuple(
                            (p.symbol, p.qty, round(p.avg_cost, 4))
                            for p in sorted(positions, key=lambda x: x.symbol)
                        ),
                    )
                    if sig != last_sig:
                        last_sig = sig
                        self._enqueue_immediate({
                            "type": "orders_sync",
                            "symbol": self.exec_symbol,
                            "orders": [o.to_dict() for o in orders],
                            "positions": [p.to_dict() for p in positions],
                        })
                else:
                    last_sig = None
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("tws_sync_loop warning: %s", exc)
                await asyncio.sleep(10.0)

    async def stop_background_tasks(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        self.recorder.stop()
        await self.ib_data.disconnect()
        await self.ib_exec.disconnect()
        await self.schwab_data.disconnect()

    async def _feed_loop(self) -> None:
        while True:
            try:
                src = self.active_data_source()
                if self.app_mode == "replay" and src == "replay" and self.replay_playing:
                    if self.parquet_feed is not None:
                        item = self.parquet_feed.next_event()
                        if item is None:
                            self.parquet_feed.seek(0.0)
                        else:
                            kind, row = item
                            if kind == "l2":
                                b, a = ParquetReplayFeed.parse_l2_row(row)
                                self._handle_l2(self.active_symbol, b, a, int(row.get("ts_ns", time.time_ns())), "replay")
                            elif kind == "trade":
                                self._on_trade(
                                    TradeTick(
                                        ts_ns=int(row.get("ts_ns", time.time_ns())),
                                        symbol=self.active_symbol,
                                        source="replay",
                                        price=float(row["price"]),
                                        size=float(row["size"]),
                                        side=str(row.get("side", "unknown")),
                                    )
                                )
                        await asyncio.sleep(max(0.005, 0.05 / max(self.replay_speed, 0.25)))
                    else:
                        book = self._ensure_book(self.active_symbol)
                        gen = self.synthetic_gens.setdefault(self.active_symbol, SyntheticFeedGenerator(book.spec))
                        bids, asks, trades = gen.next_step()
                        self._handle_l2(self.active_symbol, bids, asks, time.time_ns(), "synthetic")
                        for tr in trades:
                            self._on_trade(tr)
                        await asyncio.sleep(max(0.03, 0.22 / max(self.replay_speed, 0.25)))
                else:
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("feed_loop warning: %s", exc)
                await asyncio.sleep(0.25)

    async def _broadcast_json(self, msg: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        raw = json.dumps(msg)
        dead: List[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    async def _broadcast_loop(self) -> None:
        """Coalesces L2/trade/OFI frames at ~20 Hz (50ms) while flushing order/fill frames immediately."""
        while True:
            try:
                # 1. Flush un-coalesced immediate queue (orders, fills, positions, detector events)
                flushed = 0
                while not self._immediate_queue.empty() and flushed < 64:
                    item = self._immediate_queue.get_nowait()
                    await self._broadcast_json(item)
                    flushed += 1

                # 2. Coalesced 50ms market/heatmap/DOM/OFI frame
                now_ns = time.time_ns()
                if (now_ns - self._last_broadcast_ns) >= 50_000_000 and (self._dirty_l2 or self._pending_trades):
                    self._last_broadcast_ns = now_ns
                    self._dirty_l2 = False
                    book = self._ensure_book(self.active_symbol)
                    grouped = book.get_grouped_snapshot(self.group_ticks)
                    trades_batch = self._pending_trades
                    self._pending_trades = []
                    frame = {
                        "type": "market_frame",
                        "ts_ns": now_ns,
                        "symbol": self.active_symbol,
                        "source": self.active_data_source(),
                        "exec_target": self.active_exec_target(),
                        "bbo_bid": book.best_bid,
                        "bbo_ask": book.best_ask,
                        "last_price": book.last_price,
                        "ofi": self.detectors.get_ofi(self.active_symbol),
                        "tape": self.detectors.get_tape_metrics(self.active_symbol, book.spec),
                        "profile": book.get_profile_payload(),
                        "structural_levels": book.get_all_levels(),
                        "book": grouped,
                        "trades": trades_batch,
                    }
                    await self._broadcast_json(frame)

                await asyncio.sleep(0.015)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("broadcast_loop warning: %s", exc)
                await asyncio.sleep(0.05)

    def get_health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "app": "serve_bookmap",
            "port": int(os.environ.get("PORT", 8798)),
            "mode": self.app_mode,
            "active_symbol": self.active_symbol,
            "exec_symbol": self.exec_symbol,
            "exec_choices": execution_symbol_choices(self.active_symbol),
            "active_data_source": self.active_data_source(),
            "active_exec_target": self.active_exec_target(),
            "uptime_sec": round(time.time() - self.started_ts, 1),
            "ibkr_config": self.ibkr_cfg.to_dict(),
            "ibkr_data": self.ib_data.status(),
            "ibkr_exec": self.ib_exec.status(),
            "schwab": self.schwab_data.status(),
            "recorder": self.recorder.status(),
            "risk": self.risk_cfg.to_dict(),
            "ws_clients": len(self.ws_clients),
            "replay": {
                "playing": self.replay_playing,
                "speed": self.replay_speed,
                "parquet_active": self.parquet_feed is not None,
                "parquet_path": str(self.parquet_feed.path) if self.parquet_feed else "",
            },
        }

    def get_state_payload(self) -> Dict[str, Any]:
        book = self._ensure_book(self.active_symbol)
        exec_spec = resolve_instrument(self.exec_symbol, venue_override=self.ibkr_cfg.equity_venue_override or None)
        if self.active_exec_target() == "ibkr":
            orders = [o.to_dict() for o in self.ib_exec.get_open_orders(self.exec_symbol)]
            positions = [p.to_dict() for p in self.ib_exec.get_all_positions()]
        else:
            orders = [o.to_dict() for o in self.sim_exec.get_open_orders(self.exec_symbol)]
            positions = [p.to_dict() for p in self.sim_exec.get_all_positions()]

        return {
            "symbol": self.active_symbol,
            "exec_symbol": self.exec_symbol,
            "exec_instrument": exec_spec.to_dict(),
            "exec_choices": execution_symbol_choices(self.active_symbol),
            "tape": self.detectors.get_tape_metrics(self.active_symbol, book.spec),
            "group_ticks": self.group_ticks,
            "instrument": book.spec.to_dict(),
            "health": self.get_health_payload(),
            "orders": orders,
            "positions": positions,
            "recent_events": [e.to_dict() for e in self.detectors.get_recent_events(self.active_symbol, 40)],
            "staged_brackets": [s.to_dict() for s in self.staged_brackets.values()],
            "backfill": book.get_backfill_payload(max_columns=300, max_trades=400),
            "sessions": self.recorder.list_sessions(),
            "port_presets": IBKR_PORT_PRESETS,
        }


runtime = BookmapRuntime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.start_background_tasks()
    try:
        yield
    finally:
        await runtime.stop_background_tasks()


app = FastAPI(title="Bookmap Order-Flow & IBKR Execution Studio", version="1.0.0", lifespan=lifespan)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
async def api_health() -> JSONResponse:
    return JSONResponse(runtime.get_health_payload())


@app.post("/api/reload_dataset")
async def api_reload_dataset() -> JSONResponse:
    for sym, book in runtime.books.items():
        book.structural_levels = load_eps_structural_levels(sym)
    runtime._dirty_l2 = True
    return JSONResponse({
        "status": "reloaded",
        "symbol": runtime.active_symbol,
        "books": len(runtime.books),
    })


@app.get("/api/state")
async def api_state() -> JSONResponse:
    return JSONResponse(runtime.get_state_payload())


@app.get("/api/watchlists")
async def api_watchlists() -> JSONResponse:
    wl = load_watchlists()
    return JSONResponse({"watchlists": wl, "l1_quotes": runtime.l1_quotes})


@app.get("/api/schwab/status")
async def api_schwab_status() -> JSONResponse:
    return JSONResponse(runtime.schwab_data.status())


@app.post("/api/schwab/auth-url")
async def api_schwab_auth_url() -> JSONResponse:
    return JSONResponse({"auth_url": runtime.schwab_data.build_auth_url(), "configured": runtime.schwab_cfg.is_configured})


async def _hydrate_book_from_ibkr(sym: str) -> None:
    book = runtime._ensure_book(sym)
    if book.source in ("synthetic", "replay", "sim"):
        book.reset_session()
        runtime.detectors.reset_symbol(sym)
        runtime._pending_trades.clear()
    ok_sub, _, resolved_spec = await runtime.ib_data.subscribe_symbol(sym)
    if ok_sub and resolved_spec is not None:
        book.spec = resolved_spec
        book.min_tick = resolved_spec.min_tick
        book.decimals = resolved_spec.price_decimals
    bf = await runtime.ib_data.backfill_symbol(sym)
    book.structural_levels.update(bf["levels"])
    for t in bf["ticks"]:
        book.apply_trade(t.price, t.size, ts_ns=t.ts_ns, source="ibkr_hist")
    # Seed baseline historical columns when market is quiet/closed so real price, dots & profile render immediately
    if len(book.heatmap_columns) == 0 and book.recent_trades:
        trades_list = list(book.recent_trades)
        step_n = max(1, len(trades_list) // 120)
        mt = book.min_tick
        for tr in trades_list[::step_n]:
            bb = quantize_price(tr.price - mt, mt)
            ba = quantize_price(tr.price + mt, mt)
            book.apply_l2_snapshot(
                bids=[BookLevel(price=bb, size=1.0)],
                asks=[BookLevel(price=ba, size=1.0)],
                ts_ns=tr.ts_ns,
                source="ibkr_hist",
                record_history=True,
            )
    if book.last_price > 0:
        runtime.ib_exec.update_market_ref(sym, book.last_price, book.best_bid, book.best_ask)
        runtime._mirror_exec_market(sym, book.last_price, book.best_bid, book.best_ask)
    runtime._dirty_l2 = True


@app.post("/api/connection/connect")
async def api_connect(body: ConnectRequest) -> JSONResponse:
    prev_host = runtime.ibkr_cfg.host
    prev_port = runtime.ibkr_cfg.resolve_port()
    runtime.ibkr_cfg.host = body.ibkr_host
    runtime.ibkr_cfg.target = body.ibkr_target
    if body.ibkr_port is not None:
        runtime.ibkr_cfg.port = int(body.ibkr_port)
    new_port = runtime.ibkr_cfg.resolve_port()
    runtime.ibkr_cfg.equity_venue_override = body.equity_venue_override
    runtime.ibkr_cfg.use_extra_bidask_tbt = body.use_extra_bidask_tbt
    runtime.schwab_cfg.data_routing_mode = body.data_routing_mode

    if body.mode in ("ibkr", "hybrid") and (prev_host != body.ibkr_host or prev_port != new_port):
        if runtime.ib_data.connected:
            await runtime.ib_data.disconnect()
        if runtime.ib_exec.connected:
            await runtime.ib_exec.disconnect()

    results: Dict[str, Any] = {"ok": True, "mode": body.mode}
    if body.mode in ("ibkr", "hybrid"):
        ok_d, msg_d = await runtime.ib_data.connect()
        ok_e, msg_e = await runtime.ib_exec.connect()
        results["ibkr_data"] = {"ok": ok_d, "message": msg_d}
        results["ibkr_exec"] = {"ok": ok_e, "message": msg_e}
        if not ok_d and not ok_e:
            runtime.app_mode = "replay"
            return JSONResponse(
                {
                    "ok": False,
                    "error": (
                        f"IBKR connection failed on {body.ibkr_host}:{new_port} "
                        f"({msg_d or msg_e}). Check TWS Paper (7497) vs IB Gateway Paper (4002) and API settings."
                    ),
                    "ibkr_data": results["ibkr_data"],
                    "ibkr_exec": results["ibkr_exec"],
                    "health": runtime.get_health_payload(),
                },
                status_code=400,
            )
        runtime.app_mode = body.mode
        if ok_d:
            await _hydrate_book_from_ibkr(runtime.active_symbol)
    else:
        runtime.app_mode = body.mode

    if body.connect_schwab or body.mode == "hybrid":
        ok_s, msg_s = await runtime.schwab_data.connect()
        results["schwab"] = {"ok": ok_s, "message": msg_s}
        if ok_s:
            spec = resolve_instrument(runtime.active_symbol)
            if not spec.is_future:
                await runtime.schwab_data.subscribe_equity_book(spec.symbol)

    results["health"] = runtime.get_health_payload()
    results["state"] = runtime.get_state_payload()
    return JSONResponse(results)


@app.post("/api/connection/disconnect")
async def api_disconnect() -> JSONResponse:
    await runtime.ib_data.disconnect()
    await runtime.ib_exec.disconnect()
    await runtime.schwab_data.disconnect()
    runtime.app_mode = "replay"
    return JSONResponse({"ok": True, "health": runtime.get_health_payload()})


@app.post("/api/symbol/select")
async def api_select_symbol(body: SymbolSelectRequest) -> JSONResponse:
    sym = body.symbol.strip().upper().lstrip("/")
    if not sym:
        raise HTTPException(status_code=400, detail="Symbol required")
    runtime.active_symbol = sym
    choices = execution_symbol_choices(sym)
    if body.exec_symbol:
        runtime.set_exec_symbol(body.exec_symbol)
    elif runtime.exec_symbol not in choices:
        runtime.exec_symbol = sym
    book = runtime._ensure_book(sym)
    runtime.group_ticks = int(body.group_ticks or book.spec.default_group_ticks)

    src = runtime.active_data_source(sym)
    if src == "ibkr" and runtime.ib_data.connected:
        await _hydrate_book_from_ibkr(sym)
    elif src == "schwab" and runtime.schwab_data.connected:
        await runtime.schwab_data.subscribe_equity_book(sym)
    elif runtime.app_mode == "replay" and src == "replay" and len(book.heatmap_columns) < 10:
        runtime._preseed_synthetic(sym, steps=140)
    if book.last_price > 0:
        runtime._mirror_exec_market(sym, book.last_price, book.best_bid, book.best_ask)

    runtime._dirty_l2 = True
    return JSONResponse(runtime.get_state_payload())


@app.post("/api/symbol/exec-target")
async def api_select_exec_symbol(body: ExecSymbolSelectRequest) -> JSONResponse:
    esym = body.exec_symbol.strip().upper().lstrip("/")
    if not esym:
        raise HTTPException(status_code=400, detail="exec_symbol required")
    runtime.set_exec_symbol(esym)
    return JSONResponse(runtime.get_state_payload())


@app.post("/api/replay/control")
async def api_replay_control(body: ReplayControlRequest) -> JSONResponse:
    act = body.action.lower()
    if act == "play":
        runtime.replay_playing = True
    elif act == "pause":
        runtime.replay_playing = False
    elif act == "speed" and body.speed is not None:
        runtime.replay_speed = max(0.25, min(20.0, float(body.speed)))
    elif act == "synthetic":
        runtime.parquet_feed = None
        runtime.app_mode = "replay"
        runtime.replay_playing = True
    elif act == "load_parquet" and body.path:
        p = Path(body.path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"Parquet file not found: {p}")
        runtime.parquet_feed = ParquetReplayFeed(p)
        runtime.app_mode = "replay"
        runtime.replay_playing = True
    elif act == "seek" and body.seek is not None and runtime.parquet_feed is not None:
        runtime.parquet_feed.seek(body.seek)
    elif act == "record_start":
        runtime.recorder.start()
    elif act == "record_stop":
        runtime.recorder.stop()
    elif act == "reset_session":
        book = runtime._ensure_book(runtime.active_symbol)
        book.reset_session()
        runtime.detectors.reset_symbol(runtime.active_symbol)
        runtime._preseed_synthetic(runtime.active_symbol, steps=120)
    return JSONResponse({"ok": True, "health": runtime.get_health_payload()})


@app.post("/api/risk/config")
async def api_risk_config(body: RiskUpdateRequest) -> JSONResponse:
    data = body.model_dump(exclude_none=True)
    for k, v in data.items():
        if hasattr(runtime.risk_cfg, k):
            setattr(runtime.risk_cfg, k, v)
    return JSONResponse({"ok": True, "risk": runtime.risk_cfg.to_dict()})


@app.post("/api/risk/arm-live")
async def api_arm_live(body: ArmLiveRequest) -> JSONResponse:
    if body.armed and body.confirmation.strip().upper() != "LIVE":
        raise HTTPException(status_code=400, detail="Type LIVE to confirm arming live execution.")
    runtime.risk_cfg.live_armed = bool(body.armed)
    return JSONResponse({"ok": True, "live_armed": runtime.risk_cfg.live_armed})


def _resolve_qty(sym: str, explicit_qty: Optional[int], entry: float, stop: Optional[float]) -> int:
    if explicit_qty is not None and explicit_qty > 0:
        return int(explicit_qty)
    spec = resolve_instrument(sym)
    if runtime.risk_cfg.sizing_mode == "risk" and stop is not None and abs(entry - stop) > 0:
        max_q = runtime.risk_cfg.max_qty_for(spec)
        if not spec.is_future and entry > 0 and runtime.risk_cfg.max_notional_usd > 0:
            notional_cap_q = max(1, int(runtime.risk_cfg.max_notional_usd // (entry * spec.multiplier)))
            max_q = min(max_q, notional_cap_q)
        return compute_risk_qty(
            risk_dollars=runtime.risk_cfg.default_risk_dollars,
            entry=entry,
            stop=stop,
            multiplier=spec.multiplier,
            max_qty=max_q,
            min_qty=1,
        )
    return max(1, int(runtime.risk_cfg.default_fixed_qty))


@app.post("/api/order/place")
async def api_place_order(body: PlaceOrderBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    book = runtime._ensure_book(runtime.active_symbol if sym == runtime.exec_symbol else sym)
    ref = body.limit_price or body.stop_price or book.mid_price
    qty = _resolve_qty(sym, body.qty, ref, None)
    adaptive = body.adaptive or runtime.risk_cfg.adaptive_mode
    eff_tif = (body.tif or runtime.risk_cfg.default_tif or "DAY").upper()
    eff_override = bool(body.override_fat_finger or runtime.risk_cfg.override_fat_finger)

    if runtime.active_exec_target() == "ibkr":
        ok, msg, order = await runtime.ib_exec.place_order(
            symbol=sym,
            action=body.action,
            order_type=body.order_type,
            qty=qty,
            limit_price=body.limit_price,
            stop_price=body.stop_price,
            tif=eff_tif,
            adaptive=adaptive,
            override_fat_finger=eff_override,
        )
    else:
        ok, msg, order = runtime.sim_exec.place_order(
            symbol=sym,
            action=body.action,
            order_type=body.order_type,
            qty=qty,
            limit_price=body.limit_price,
            stop_price=body.stop_price,
            tif=eff_tif,
            adaptive=adaptive,
            override_fat_finger=eff_override,
        )
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "order": order.to_dict() if order else None})


@app.post("/api/order/bracket")
async def api_place_bracket(body: PlaceBracketBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    book = runtime._ensure_book(runtime.active_symbol if sym == runtime.exec_symbol else sym)
    spec = resolve_instrument(sym)
    is_buy = body.action.upper() == "BUY"
    ref = body.entry_price or (book.best_ask if is_buy else book.best_bid) or book.mid_price or spec.base_price
    default_stop_tks = runtime.risk_cfg.default_stop_ticks if spec.is_future else runtime.risk_cfg.default_equity_stop_ticks
    stop_dist = default_stop_tks * spec.min_tick
    stop_px = body.stop_price if (body.stop_price and body.stop_price > 0) else quantize_price(
        ref - stop_dist if is_buy else ref + stop_dist, spec.min_tick
    )
    tp1_px = body.tp1_price if body.tp1_price is not None else quantize_price(
        ref + stop_dist * runtime.risk_cfg.default_tp1_r if is_buy else ref - stop_dist * runtime.risk_cfg.default_tp1_r,
        spec.min_tick,
    )
    tp2_px = body.tp2_price if body.tp2_price is not None else quantize_price(
        ref + stop_dist * runtime.risk_cfg.default_tp2_r if is_buy else ref - stop_dist * runtime.risk_cfg.default_tp2_r,
        spec.min_tick,
    )
    qty = _resolve_qty(sym, body.qty, ref, stop_px)
    eff_tif = (body.tif or runtime.risk_cfg.default_tif or "DAY").upper()
    eff_override = bool(body.override_fat_finger or runtime.risk_cfg.override_fat_finger)
    req = BracketRequest(
        symbol=sym,
        action=body.action.upper(),
        qty=qty,
        entry_type=body.entry_type.upper(),
        entry_price=body.entry_price,
        stop_price=stop_px,
        tp1_price=tp1_px,
        tp2_price=tp2_px,
        split_bracket=runtime.risk_cfg.split_bracket if body.split_bracket is None else body.split_bracket,
        tif=eff_tif,
        outside_rth=runtime.risk_cfg.allow_outside_rth,
        adaptive=body.adaptive or runtime.risk_cfg.adaptive_mode,
        override_fat_finger=eff_override,
    )
    if runtime.active_exec_target() == "ibkr":
        ok, msg, orders = await runtime.ib_exec.place_bracket(req)
    else:
        ok, msg, orders = runtime.sim_exec.place_bracket(req)
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "orders": [o.to_dict() for o in orders]})


@app.post("/api/order/modify")
async def api_modify_order(body: ModifyOrderBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    req = OrderModifyRequest(
        order_id=body.order_id,
        symbol=sym,
        new_price=body.new_price,
        new_stop_price=body.new_stop_price,
        new_qty=body.new_qty,
        override_fat_finger=body.override_fat_finger,
    )
    if runtime.active_exec_target() == "ibkr":
        ok, msg, order = await runtime.ib_exec.modify_order(req)
    else:
        ok, msg, order = runtime.sim_exec.modify_order(req)
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "message": msg, "order": order.to_dict() if order else None})


@app.post("/api/order/modify-batch")
async def api_modify_order_batch(body: ModifyBatchBody) -> JSONResponse:
    """Execute multi-leg order edits sequentially so IBKR TWS never races concurrent edits."""
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    use_ib = runtime.active_exec_target() == "ibkr"
    for item in body.modifications:
        sym = (item.symbol or runtime.exec_symbol).upper()
        req = OrderModifyRequest(
            order_id=item.order_id,
            symbol=sym,
            new_price=item.new_price,
            new_stop_price=item.new_stop_price,
            new_qty=item.new_qty,
            override_fat_finger=item.override_fat_finger,
        )
        if use_ib:
            ok, msg, order = await runtime.ib_exec.modify_order(req)
            await asyncio.sleep(0.05)
        else:
            ok, msg, order = runtime.sim_exec.modify_order(req)
        if ok and order:
            results.append(order.to_dict())
        else:
            errors.append(f"#{item.order_id}: {msg}")
    if errors and not results:
        return JSONResponse({"ok": False, "error": "; ".join(errors), "orders": []}, status_code=400)
    return JSONResponse({"ok": len(errors) == 0, "orders": results, "errors": errors})


@app.post("/api/orders/sync")
async def api_sync_orders() -> JSONResponse:
    if runtime.active_exec_target() == "ibkr":
        orders = await runtime.ib_exec.sync_open_orders(runtime.exec_symbol)
        positions = runtime.ib_exec.get_all_positions()
    else:
        orders = runtime.sim_exec.get_open_orders(runtime.exec_symbol)
        positions = runtime.sim_exec.get_all_positions()
    return JSONResponse({
        "ok": True,
        "orders": [o.to_dict() for o in orders],
        "positions": [p.to_dict() for p in positions],
    })


@app.post("/api/order/cancel")
async def api_cancel_order(body: CancelOrderBody) -> JSONResponse:
    if runtime.active_exec_target() == "ibkr":
        ok, msg = await runtime.ib_exec.cancel_order(body.order_id)
    else:
        ok, msg = runtime.sim_exec.cancel_order(body.order_id)
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "message": msg})


@app.post("/api/order/cancel-level")
async def api_cancel_level(body: CancelLevelBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    if runtime.active_exec_target() == "ibkr":
        cnt = await runtime.ib_exec.cancel_price_level(sym, body.price)
    else:
        cnt = runtime.sim_exec.cancel_price_level(sym, body.price)
    return JSONResponse({"ok": True, "cancelled": cnt})


@app.post("/api/order/action")
async def api_order_action(body: ActionBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    book = runtime._ensure_book(runtime.active_symbol if sym == runtime.exec_symbol else sym)
    exec_spec = resolve_instrument(sym)
    act = body.action.lower()
    use_ib = runtime.active_exec_target() == "ibkr"
    qty = int(body.qty or runtime.risk_cfg.default_fixed_qty or exec_spec.default_qty)

    async def _submit_entry(side: str, otype: str, price: Optional[float]) -> JSONResponse:
        spec = exec_spec
        is_buy = side == "BUY"
        ref = price or (book.best_ask if is_buy else book.best_bid) or book.mid_price or spec.base_price
        if body.attach_bracket:
            default_stop_tks = runtime.risk_cfg.default_stop_ticks if spec.is_future else runtime.risk_cfg.default_equity_stop_ticks
            stop_dist = default_stop_tks * spec.min_tick
            stop_px = quantize_price(ref - stop_dist if is_buy else ref + stop_dist, spec.min_tick)
            tp1_px = quantize_price(
                ref + stop_dist * runtime.risk_cfg.default_tp1_r if is_buy else ref - stop_dist * runtime.risk_cfg.default_tp1_r,
                spec.min_tick,
            )
            tp2_px = quantize_price(
                ref + stop_dist * runtime.risk_cfg.default_tp2_r if is_buy else ref - stop_dist * runtime.risk_cfg.default_tp2_r,
                spec.min_tick,
            )
            eff_qty = _resolve_qty(sym, body.qty, ref, stop_px)
            eff_tif = (runtime.risk_cfg.default_tif or "DAY").upper()
            eff_override = bool((otype == "MKT") or runtime.risk_cfg.override_fat_finger)
            req = BracketRequest(
                symbol=sym,
                action=side,
                qty=eff_qty,
                entry_type=otype,
                entry_price=price,
                stop_price=stop_px,
                tp1_price=tp1_px,
                tp2_price=tp2_px,
                split_bracket=runtime.risk_cfg.split_bracket,
                tif=eff_tif,
                outside_rth=runtime.risk_cfg.allow_outside_rth,
                adaptive=runtime.risk_cfg.adaptive_mode,
                override_fat_finger=eff_override,
            )
            if use_ib:
                ok, msg, orders = await runtime.ib_exec.place_bracket(req)
            else:
                ok, msg, orders = runtime.sim_exec.place_bracket(req)
            return JSONResponse(
                {"ok": ok, "message": msg, "orders": [o.to_dict() for o in orders]},
                status_code=200 if ok else 400,
            )
        eff_tif = (runtime.risk_cfg.default_tif or "DAY").upper()
        eff_override = bool((otype == "MKT") or runtime.risk_cfg.override_fat_finger)
        if use_ib:
            ok, msg, o = await runtime.ib_exec.place_order(
                sym, side, otype, qty, limit_price=price, tif=eff_tif, adaptive=runtime.risk_cfg.adaptive_mode, override_fat_finger=eff_override
            )
        else:
            ok, msg, o = runtime.sim_exec.place_order(
                sym, side, otype, qty, limit_price=price, tif=eff_tif, adaptive=runtime.risk_cfg.adaptive_mode, override_fat_finger=eff_override
            )
        return JSONResponse({"ok": ok, "message": msg, "order": o.to_dict() if o else None}, status_code=200 if ok else 400)

    if act == "join_bid":
        return await _submit_entry("BUY", "LMT", book.best_bid or book.last_price)

    if act == "join_ask":
        return await _submit_entry("SELL", "LMT", book.best_ask or book.last_price)

    if act == "lift_ask":
        return await _submit_entry("BUY", "MKT", None)

    if act == "hit_bid":
        return await _submit_entry("SELL", "MKT", None)

    if act == "breakeven":
        moved = await runtime.ib_exec.move_stops_to_breakeven(sym) if use_ib else runtime.sim_exec.move_stops_to_breakeven(sym)
        return JSONResponse({"ok": True, "moved": moved})

    if act == "scale_50":
        if use_ib:
            pos = next((p for p in runtime.ib_exec.get_all_positions() if p.symbol == sym), None)
            if not pos or pos.qty == 0:
                return JSONResponse({"ok": False, "error": "No open position"}, status_code=400)
            half = max(1, abs(pos.qty) // 2)
            opp = "SELL" if pos.qty > 0 else "BUY"
            ok, msg, _ = await runtime.ib_exec.place_order(sym, opp, "MKT", half, override_fat_finger=True)
        else:
            ok, msg = runtime.sim_exec.scale_out_half(sym)
        return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 400)

    if act == "reverse":
        if use_ib:
            if not runtime.risk_cfg.reverse_unlocked:
                return JSONResponse({"ok": False, "error": "Reverse action is locked in Risk Settings."}, status_code=400)
            pos = next((p for p in runtime.ib_exec.get_all_positions() if p.symbol == sym), None)
            if not pos or pos.qty == 0:
                return JSONResponse({"ok": False, "error": "No open position"}, status_code=400)
            await runtime.ib_exec.cancel_all(sym)
            opp = "SELL" if pos.qty > 0 else "BUY"
            ok, msg, _ = await runtime.ib_exec.place_order(sym, opp, "MKT", abs(pos.qty) * 2, override_fat_finger=True)
        else:
            ok, msg = runtime.sim_exec.reverse_position(sym)
        return JSONResponse({"ok": ok, "message": msg}, status_code=200 if ok else 400)

    if act == "cancel_all":
        cnt = await runtime.ib_exec.cancel_all(sym) if use_ib else runtime.sim_exec.cancel_all(sym)
        return JSONResponse({"ok": True, "cancelled": cnt})

    if act == "flatten":
        res = await runtime.ib_exec.flatten_and_cancel_all(sym) if use_ib else runtime.sim_exec.flatten_and_cancel_all(sym)
        return JSONResponse({"ok": True, **res})

    raise HTTPException(status_code=400, detail=f"Unknown action: {act}")


@app.post("/api/order/stage-from-event")
async def api_stage_from_event(body: StageFromEventBody) -> JSONResponse:
    ev = next((e for e in runtime.detectors.events if e.id == body.event_id), None)
    if ev is None:
        raise HTTPException(status_code=404, detail=f"Detector event {body.event_id} not found")
    exec_sym = runtime.exec_symbol if ev.symbol == runtime.active_symbol else ev.symbol
    spec = resolve_instrument(exec_sym)
    is_bull = ev.bias != "bear"
    action = "BUY" if is_bull else "SELL"
    entry = quantize_price(ev.price, spec.min_tick)
    default_stop_tks = runtime.risk_cfg.default_stop_ticks if spec.is_future else runtime.risk_cfg.default_equity_stop_ticks
    stop_dist = default_stop_tks * spec.min_tick
    stop = quantize_price(entry - stop_dist if is_bull else entry + stop_dist, spec.min_tick)
    tp1 = quantize_price(entry + stop_dist * runtime.risk_cfg.default_tp1_r if is_bull else entry - stop_dist * runtime.risk_cfg.default_tp1_r, spec.min_tick)
    tp2 = quantize_price(entry + stop_dist * runtime.risk_cfg.default_tp2_r if is_bull else entry - stop_dist * runtime.risk_cfg.default_tp2_r, spec.min_tick)
    max_q = runtime.risk_cfg.max_qty_for(spec)
    if not spec.is_future and entry > 0 and runtime.risk_cfg.max_notional_usd > 0:
        max_q = min(max_q, max(1, int(runtime.risk_cfg.max_notional_usd // (entry * spec.multiplier))))
    qty = compute_risk_qty(
        risk_dollars=runtime.risk_cfg.default_risk_dollars,
        entry=entry,
        stop=stop,
        multiplier=spec.multiplier,
        max_qty=max_q,
        min_qty=2 if runtime.risk_cfg.split_bracket else 1,
    )
    staged = StagedBracket(
        stage_id=uuid.uuid4().hex[:8],
        symbol=exec_sym,
        action=action,
        qty=qty,
        entry_price=entry,
        stop_price=stop,
        tp1_price=tp1,
        tp2_price=tp2,
        split_bracket=runtime.risk_cfg.split_bracket,
        source_event_id=ev.id,
        event_type=ev.event_type,
        level_context=ev.level_context,
        risk_dollars=round(abs(entry - stop) * qty * spec.multiplier, 2),
        score=ev.score,
    )
    runtime.staged_brackets[staged.stage_id] = staged
    return JSONResponse({"ok": True, "staged": staged.to_dict()})


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    await ws.accept()
    runtime.ws_clients.add(ws)
    try:
        # Send initial state hydration immediately
        await ws.send_text(json.dumps({"type": "init_state", "state": runtime.get_state_payload()}))
        while True:
            # Keep socket alive and accept optional client pings
            raw = await ws.receive_text()
            if raw == "ping":
                await ws.send_text(json.dumps({"type": "pong", "ts_ns": time.time_ns()}))
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        runtime.ws_clients.discard(ws)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bookmap Order-Flow, DOM & IBKR Execution Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8798)))
    args = parser.parse_args()
    os.environ["PORT"] = str(args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
