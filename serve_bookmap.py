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
import re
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
from bookmap.zones import ZoneReactionTracker, ZoneStore, build_auto_zones
from live_charts.watchlist_store import WatchlistStore

BOOKMAP_FAVORITES_NAME = "Bookmap Favorites"

logger = logging.getLogger("serve_bookmap")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "bookmap" / "static"


# --- Pydantic Request Schemas ---
class ConnectRequest(BaseModel):
    mode: str = "ibkr"  # replay | ibkr | hybrid
    ibkr_target: str = "tws_live"  # gateway_paper | tws_paper | gateway_live | tws_live
    ibkr_host: str = "127.0.0.1"
    ibkr_port: Optional[int] = None
    data_routing_mode: str = "auto_hybrid"  # auto_hybrid | ibkr_only | schwab_equities | replay
    connect_schwab: bool = False
    equity_venue_override: str = ""
    equity_depth_rows: Optional[int] = None
    use_extra_bidask_tbt: bool = False


class ZoneAddRequest(BaseModel):
    symbol: Optional[str] = None
    label: str = ""
    low: float
    high: Optional[float] = None
    color: str = "#38bdf8"
    alert: bool = True
    tol_ticks: Optional[int] = None


class ZoneUpdateRequest(BaseModel):
    symbol: Optional[str] = None
    id: str
    enabled: Optional[bool] = None
    alert: Optional[bool] = None


class ZoneRemoveRequest(BaseModel):
    symbol: Optional[str] = None
    id: str


class ZoneSettingsRequest(BaseModel):
    symbol: Optional[str] = None
    show_daily_mas: Optional[bool] = None
    show_hourly_mas: Optional[bool] = None
    show_4h_mas: Optional[bool] = None
    show_intraday_mas: Optional[bool] = None
    show_drendel_gaps: Optional[bool] = None
    show_trendlab_pivots: Optional[bool] = None
    zone_tol_ticks: Optional[int] = None


class SymbolSelectRequest(BaseModel):
    symbol: str
    group_ticks: Optional[int] = None
    exec_symbol: Optional[str] = None
    tab_id: Optional[str] = None


class ExecSymbolSelectRequest(BaseModel):
    exec_symbol: str
    symbol: Optional[str] = None
    tab_id: Optional[str] = None


class WatchlistCreateBody(BaseModel):
    name: str
    symbols: Optional[List[str]] = None


class WatchlistDeleteBody(BaseModel):
    name: str


class WatchlistSymbolBody(BaseModel):
    name: str
    symbol: str


class FavoriteToggleBody(BaseModel):
    symbol: Optional[str] = None


class ReplayControlRequest(BaseModel):
    action: str  # play | pause | speed | synthetic | load_parquet | record_start | record_stop | reset_session
    speed: Optional[float] = None
    path: Optional[str] = None
    seek: Optional[float] = None
    symbol: Optional[str] = None
    tab_id: Optional[str] = None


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
    default_stop_pts: Optional[float] = None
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
    stop_pts: Optional[float] = None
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
    new_order_type: Optional[str] = None
    override_fat_finger: bool = False
    client_id: Optional[int] = None


class ModifyBatchBody(BaseModel):
    modifications: List[ModifyOrderBody]


class CancelOrderBody(BaseModel):
    order_id: int
    client_id: Optional[int] = None


class CancelLevelBody(BaseModel):
    symbol: Optional[str] = None
    price: float


class ActionBody(BaseModel):
    symbol: Optional[str] = None
    action: str  # join_bid | join_ask | lift_ask | hit_bid | breakeven | scale_25 | scale_50 | scale_75 | scale_pct | reverse | cancel_all | flatten
    qty: Optional[int] = None
    pct: Optional[float] = None
    attach_bracket: bool = False
    stop_pts: Optional[float] = None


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
        self._preferred_exec_by_symbol: Dict[str, str] = {}
        self.group_ticks: int = 1
        self.app_mode: str = "replay"  # replay | ibkr | hybrid
        self.started_ts: float = time.time()

        self.books: Dict[str, OrderBookState] = {}
        self.detectors = MicrostructureEngine(cooldown_sec=8.0, max_events=200)
        self.zone_store = ZoneStore()
        self.watchlist_store = WatchlistStore()
        self.zone_tracker = ZoneReactionTracker()
        self.bars_5m_cache: Dict[str, List[Dict[str, Any]]] = {}
        self.bars_1h_cache: Dict[str, List[Dict[str, Any]]] = {}
        self.bars_1d_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._last_intraday_zone_refresh: Dict[str, float] = {}
        self.zone_reactions: Dict[str, List[Dict[str, Any]]] = {}
        self._zones_ver_by_sym: Dict[str, int] = {}
        self._last_zone_eval_by_sym_ns: Dict[str, int] = {}
        self.recorder = SessionRecorder()
        self.recorded_symbols: List[str] = []
        self.l1_quotes: Dict[str, Dict[str, Any]] = {}
        self.staged_brackets: Dict[str, StagedBracket] = {}

        # Per-tab WebSocket clients & un-coalesced immediate event queue
        self.ws_clients: Dict[WebSocket, Dict[str, Any]] = {}
        self.tab_views: Dict[str, Dict[str, Any]] = {}
        self._immediate_queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=2000)
        self._pending_trades_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        self._dirty_l2_syms: Set[str] = set()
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

        # Background tasks & auto-connect flag (enabled by default in main(), off during unit tests)
        self.auto_connect_ibkr: bool = os.environ.get("BOOKMAP_AUTO_CONNECT", "").strip().lower() in ("1", "true", "yes")
        self._tasks: List[asyncio.Task] = []
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        # Pre-seed active book & warm history so the UI opens immediately alive
        self._ensure_book(self.active_symbol)
        self._preseed_synthetic(self.active_symbol, steps=180)

    def refresh_zones(self, symbol: str) -> List[Dict[str, Any]]:
        sym = symbol.upper().lstrip("/")
        book = self.books.get(sym)
        if book is None:
            return []
        settings = self.zone_store.get_settings(sym)
        ref_px = book.last_price or book.mid_price or book.spec.base_price
        auto_z = build_auto_zones(
            sym,
            book.spec,
            settings,
            bars_1h=self.bars_1h_cache.get(sym),
            bars_1d=self.bars_1d_cache.get(sym),
            bars_5m=self.bars_5m_cache.get(sym),
            ref_price=ref_px,
        )
        custom_z = self.zone_store.get_custom_zones(sym)
        merged = custom_z + auto_z
        book.zones = merged
        self._zones_ver_by_sym[sym] = self._zones_ver_by_sym.get(sym, 0) + 1
        return merged

    def watched_symbols(self) -> Set[str]:
        syms: Set[str] = {info["symbol"] for info in self.ws_clients.values() if info.get("symbol")}
        if not syms:
            syms.add(self.active_symbol)
        return syms

    def tracked_symbols(self) -> Set[str]:
        syms = self.watched_symbols() | set(self.recorded_symbols)
        if self.recorder.enabled:
            syms.update(self.ib_data.slots.status().get("warm_symbols") or [])
            syms.update(self.schwab_data.status().get("subscribed_books") or [])
        return {s for s in syms if s}

    def resolve_tab_view(self, tab_id: Optional[str], symbol: Optional[str] = None) -> Dict[str, Any]:
        if symbol:
            sym = symbol.strip().upper().lstrip("/")
            if tab_id and tab_id in self.tab_views and self.tab_views[tab_id]["symbol"] == sym:
                return dict(self.tab_views[tab_id])
            choices = execution_symbol_choices(sym)
            pref = self._preferred_exec_by_symbol.get(sym)
            esym = pref if pref in choices else sym
            book = self._ensure_book(sym)
            return {"symbol": sym, "exec_symbol": esym, "group_ticks": int(book.spec.default_group_ticks)}
        if tab_id and tab_id in self.tab_views:
            return dict(self.tab_views[tab_id])
        return {
            "symbol": self.active_symbol,
            "exec_symbol": self.exec_symbol,
            "group_ticks": int(self.group_ticks),
        }

    def set_tab_view(
        self,
        tab_id: Optional[str],
        symbol: str,
        exec_symbol: Optional[str] = None,
        group_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        sym = symbol.strip().upper().lstrip("/")
        choices = execution_symbol_choices(sym)
        if exec_symbol:
            esym = exec_symbol.strip().upper().lstrip("/")
            resolve_instrument(esym)
            self._preferred_exec_by_symbol[sym] = esym
        else:
            prev_tab = self.tab_views.get(tab_id) if tab_id else None
            if prev_tab and prev_tab.get("symbol") == sym and prev_tab.get("exec_symbol") in choices:
                esym = str(prev_tab["exec_symbol"])
            else:
                pref = self._preferred_exec_by_symbol.get(sym)
                esym = pref if pref in choices else sym
        book = self._ensure_book(sym)
        gt = int(group_ticks or book.spec.default_group_ticks)
        view = {"symbol": sym, "exec_symbol": esym, "group_ticks": gt}

        if tab_id:
            self.tab_views[tab_id] = dict(view)
            for ws, info in self.ws_clients.items():
                if info.get("tab_id") == tab_id:
                    info.update(view)
            other_tabs = {
                info.get("tab_id")
                for info in self.ws_clients.values()
                if info.get("tab_id") and info.get("tab_id") != tab_id
            }
            if not other_tabs and not self.recorder.enabled:
                self.active_symbol = sym
                self.exec_symbol = esym
                self.group_ticks = gt
        else:
            self.active_symbol = sym
            self.exec_symbol = esym
            self.group_ticks = gt
            for ws, info in self.ws_clients.items():
                if info.get("tab_id") is None:
                    info.update(view)
        return view

    def chart_book_for_exec_symbol(self, exec_sym: str) -> OrderBookState:
        esym = exec_sym.strip().upper().lstrip("/")
        if esym == self.exec_symbol:
            return self._ensure_book(self.active_symbol)
        for info in self.ws_clients.values():
            if info.get("exec_symbol") == esym and info.get("symbol"):
                return self._ensure_book(info["symbol"])
        for info in self.tab_views.values():
            if info.get("exec_symbol") == esym and info.get("symbol"):
                return self._ensure_book(info["symbol"])
        return self._ensure_book(esym)

    def build_recording_metadata(self) -> Dict[str, Any]:
        for sym in list(self.recorded_symbols) or [self.active_symbol]:
            self._ensure_book(sym)
        zones_by_sym: Dict[str, List[Dict[str, Any]]] = {}
        levels_by_sym: Dict[str, Dict[str, float]] = {}
        specs_by_sym: Dict[str, Dict[str, Any]] = {}
        for sym, book in self.books.items():
            zones_by_sym[sym] = [dict(z) for z in (book.zones or [])]
            levels_by_sym[sym] = dict(book.get_all_levels())
            specs_by_sym[sym] = book.spec.to_dict()
        return {
            "mode": self.app_mode,
            "active_symbol": self.active_symbol,
            "exec_symbol": self.exec_symbol,
            "recorded_symbols": list(self.recorded_symbols),
            "zones_by_symbol": zones_by_sym,
            "levels_by_symbol": levels_by_sym,
            "specs_by_symbol": specs_by_sym,
        }

    def _ensure_book(self, symbol: str) -> OrderBookState:
        sym = symbol.upper().lstrip("/")
        if sym not in self.books:
            spec = resolve_instrument(
                sym,
                venue_override=self.ibkr_cfg.equity_venue_override or None,
                equity_depth_rows=self.ibkr_cfg.equity_depth_rows,
            )
            book = OrderBookState(spec)
            book.structural_levels = load_eps_structural_levels(sym)
            self.books[sym] = book
            self.refresh_zones(sym)
        return self.books[sym]

    def _mirror_exec_market(self, source_sym: str, last_price: float, bid: float, ask: float) -> None:
        if last_price <= 0:
            return
        targets: Set[str] = set()
        if source_sym == self.active_symbol and self.exec_symbol != source_sym:
            targets.add(self.exec_symbol)
        pref = self._preferred_exec_by_symbol.get(source_sym)
        if pref and pref != source_sym:
            targets.add(pref)
        for info in self.ws_clients.values():
            if info.get("symbol") == source_sym and info.get("exec_symbol") and info["exec_symbol"] != source_sym:
                targets.add(info["exec_symbol"])
        for info in self.tab_views.values():
            if info.get("symbol") == source_sym and info.get("exec_symbol") and info["exec_symbol"] != source_sym:
                targets.add(info["exec_symbol"])
        for tgt in targets:
            self.sim_exec.update_market(tgt, last_price, bid, ask)
            self.ib_exec.update_market_ref(tgt, last_price, bid, ask)

    def set_exec_symbol(self, sym: str) -> str:
        clean = str(sym or self.active_symbol).strip().upper().lstrip("/")
        resolve_instrument(clean)
        self.exec_symbol = clean
        self._preferred_exec_by_symbol[self.active_symbol] = clean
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
        self._dirty_l2_syms.add(symbol)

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
        watched = self.watched_symbols()
        for ev in events:
            self.recorder.record_event(ev)
            if symbol in watched:
                self._enqueue_immediate(ev.to_dict())
        self.ib_exec.update_market_ref(symbol, book.last_price, book.best_bid, book.best_ask)
        self._mirror_exec_market(symbol, book.last_price, book.best_bid, book.best_ask)
        if symbol in watched:
            self._dirty_l2_syms.add(symbol)

    def _update_live_5m_bar(self, symbol: str, price: float, ts_ns: int) -> None:
        sym = symbol.upper().lstrip("/")
        bars = self.bars_5m_cache.get(sym)
        if not bars or price <= 0 or ts_ns <= 0:
            return
        ts_s = int(ts_ns // 1_000_000_000)
        bkt = (ts_s // 300) * 300
        last = bars[-1]
        last_t = int(last.get("time") or 0)
        rolled = False
        if bkt == last_t:
            last["high"] = max(float(last.get("high") or price), price)
            last["low"] = min(float(last.get("low") or price), price)
            last["close"] = price
        elif bkt > last_t:
            bars.append({
                "time": bkt,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": 0.0,
            })
            if len(bars) > 1000:
                del bars[:-1000]
            rolled = True
        else:
            return
        now_m = time.monotonic()
        if rolled or (now_m - self._last_intraday_zone_refresh.get(sym, 0.0)) >= 30.0:
            self._last_intraday_zone_refresh[sym] = now_m
            if self.zone_store.get_settings(sym).get("show_intraday_mas", True):
                self.refresh_zones(sym)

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
            self._update_live_5m_bar(tick.symbol, classified.price, classified.ts_ns)
            self.zone_tracker.record_trade(tick.symbol, classified.price, classified.side, classified.size, classified.ts_ns)
            self.sim_exec.update_market(tick.symbol, classified.price, book.best_bid, book.best_ask)
            self.ib_exec.update_market_ref(tick.symbol, classified.price, book.best_bid, book.best_ask)
            self._mirror_exec_market(tick.symbol, classified.price, book.best_bid, book.best_ask)
            events = self.detectors.on_trade(book, classified)
            watched = self.watched_symbols()
            for ev in events:
                self.recorder.record_event(ev)
                if tick.symbol in watched:
                    self._enqueue_immediate(ev.to_dict())
            if tick.symbol in watched:
                buf = self._pending_trades_by_sym.setdefault(tick.symbol, [])
                buf.append(classified.to_dict())
                if len(buf) > 250:
                    del buf[:-250]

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
        """Reconciles external TWS cancellations/modifications into Bookmap every ~4 seconds."""
        last_sigs: Dict[str, tuple] = {}
        while True:
            try:
                if self.ib_exec.connected:
                    exec_syms = {self.exec_symbol} | {
                        info["exec_symbol"] for info in self.ws_clients.values() if info.get("exec_symbol")
                    }
                    positions = self.ib_exec.get_all_positions()
                    pos_sig = tuple(
                        (p.symbol, p.qty, round(p.avg_cost, 4), round(p.unrealized_pnl, 2))
                        for p in sorted(positions, key=lambda x: x.symbol)
                    )
                    for esym in sorted(exec_syms):
                        orders = await self.ib_exec.sync_open_orders(esym)
                        sig = (
                            esym,
                            tuple(
                                (o.order_id, o.client_id, o.status, o.limit_price, o.stop_price, o.qty)
                                for o in sorted(orders, key=lambda x: (x.client_id, x.order_id))
                            ),
                            pos_sig,
                        )
                        if sig != last_sigs.get(esym):
                            last_sigs[esym] = sig
                            self._enqueue_immediate({
                                "type": "orders_sync",
                                "symbol": esym,
                                "orders": [o.to_dict() for o in orders],
                                "positions": [p.to_dict() for p in positions],
                            })
                else:
                    last_sigs.clear()
                await asyncio.sleep(4.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("tws_sync_loop warning: %s", exc)
                await asyncio.sleep(4.0)

    async def stop_background_tasks(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        self.recorder.stop()
        self.recorded_symbols = []
        self.ib_data.slots.set_pinned([])
        await self.ib_data.disconnect()
        await self.ib_exec.disconnect()
        await self.schwab_data.disconnect()

    async def _feed_loop(self) -> None:
        while True:
            try:
                if self.app_mode == "replay" and self.replay_playing:
                    if not self.ws_clients and not self.recorder.enabled:
                        await asyncio.sleep(0.5)
                        continue
                    if self.parquet_feed is not None and self.active_data_source() == "replay":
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
                    elif self.parquet_feed is None:
                        stepped = False
                        for sym in sorted(self.tracked_symbols()):
                            if self.active_data_source(sym) != "replay":
                                continue
                            book = self._ensure_book(sym)
                            gen = self.synthetic_gens.setdefault(sym, SyntheticFeedGenerator(book.spec))
                            bids, asks, trades = gen.next_step()
                            self._handle_l2(sym, bids, asks, time.time_ns(), "synthetic")
                            for tr in trades:
                                self._on_trade(tr)
                            stepped = True
                        if stepped:
                            await asyncio.sleep(max(0.03, 0.22 / max(self.replay_speed, 0.25)))
                        else:
                            await asyncio.sleep(0.1)
                    else:
                        await asyncio.sleep(0.1)
                else:
                    await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("feed_loop warning: %s", exc)
                await asyncio.sleep(0.25)

    async def _send_to_clients(self, msg: Dict[str, Any], clients: List[WebSocket]) -> None:
        if not clients:
            return
        raw = json.dumps(msg)
        dead: List[WebSocket] = []
        for ws in clients:
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.pop(ws, None)

    async def _broadcast_json(self, msg: Dict[str, Any]) -> None:
        if not self.ws_clients:
            return
        await self._send_to_clients(msg, list(self.ws_clients.keys()))

    async def _broadcast_loop(self) -> None:
        """Coalesces per-symbol L2/trade/OFI frames at ~20 Hz (50ms) and routes each tab its own symbol."""
        while True:
            try:
                # 1. Flush un-coalesced immediate queue (orders, fills, positions, detector events, health)
                flushed = 0
                while not self._immediate_queue.empty() and flushed < 64:
                    item = self._immediate_queue.get_nowait()
                    if item.get("type") == "detector_event" and item.get("symbol"):
                        ev_sym = item["symbol"]
                        targets = [ws for ws, info in list(self.ws_clients.items()) if info.get("symbol") == ev_sym]
                        await self._send_to_clients(item, targets)
                    else:
                        await self._broadcast_json(item)
                    flushed += 1

                now_ns = time.time_ns()

                # 2. Evaluate live Zone Reactions (~5 Hz per tracked/recorded symbol, even if viewed in another tab)
                for sym in list(self.tracked_symbols()):
                    book = self.books.get(sym)
                    if book is None or book.last_price <= 0:
                        continue
                    last_z = self._last_zone_eval_by_sym_ns.get(sym, 0)
                    if (now_ns - last_z) >= 200_000_000:
                        self._last_zone_eval_by_sym_ns[sym] = now_ns
                        reactions, z_events = self.zone_tracker.evaluate(
                            book=book,
                            zones=book.zones,
                            ofi=self.detectors.get_ofi(sym),
                            recent_events=self.detectors.get_recent_events(sym, 50),
                            now_ns=now_ns,
                        )
                        self.zone_reactions[sym] = reactions
                        watched = self.watched_symbols()
                        for zev in z_events:
                            self.detectors.events.append(zev)
                            self.recorder.record_event(zev)
                            if sym in watched:
                                self._enqueue_immediate(zev.to_dict())

                # 3. Coalesced 100ms (10 Hz) market/heatmap/DOM/OFI frame routed per subscribed tab symbol & group_ticks
                if (now_ns - self._last_broadcast_ns) >= 100_000_000 and (self._dirty_l2_syms or self._pending_trades_by_sym):
                    self._last_broadcast_ns = now_ns
                    dirty_syms = set(self._dirty_l2_syms) | set(self._pending_trades_by_sym.keys())
                    self._dirty_l2_syms.clear()
                    for sym in dirty_syms:
                        trades_batch = self._pending_trades_by_sym.pop(sym, [])
                        sym_clients = [
                            (ws, info)
                            for ws, info in list(self.ws_clients.items())
                            if info.get("symbol") == sym
                        ]
                        if not sym_clients:
                            continue
                        book = self._ensure_book(sym)
                        cur_zver = self._zones_ver_by_sym.get(sym, 0)
                        # Group recipients by (group_ticks, needs_zones) so unchanged zones aren't re-serialized every frame
                        by_key: Dict[Tuple[int, bool], List[Tuple[WebSocket, Dict[str, Any]]]] = {}
                        for ws, info in sym_clients:
                            gt = int(info.get("group_ticks") or book.spec.default_group_ticks)
                            needs_z = info.get("zones_ver") != cur_zver
                            by_key.setdefault((gt, needs_z), []).append((ws, info))
                        src = self.active_data_source(sym)
                        exec_tgt = self.active_exec_target()
                        ofi = self.detectors.get_ofi(sym)
                        tape = self.detectors.get_tape_metrics(sym, book.spec)
                        profile = book.get_profile_payload()
                        lvls = book.get_all_levels()
                        z_rx = self.zone_reactions.get(sym, [])
                        for (gt, needs_z), entries in by_key.items():
                            frame: Dict[str, Any] = {
                                "type": "market_frame",
                                "ts_ns": now_ns,
                                "symbol": sym,
                                "source": src,
                                "exec_target": exec_tgt,
                                "bbo_bid": book.best_bid,
                                "bbo_ask": book.best_ask,
                                "last_price": book.last_price,
                                "ofi": ofi,
                                "tape": tape,
                                "profile": profile,
                                "structural_levels": lvls,
                                "zone_reactions": z_rx,
                                "book": book.get_grouped_snapshot(gt),
                                "trades": trades_batch,
                            }
                            if needs_z:
                                frame["zones"] = book.zones
                            clients = [ws for ws, _ in entries]
                            await self._send_to_clients(frame, clients)
                            if needs_z:
                                for _, info in entries:
                                    info["zones_ver"] = cur_zver

                is_active = bool(self.ws_clients or self.recorder.enabled or not self._immediate_queue.empty())
                await asyncio.sleep(0.04 if is_active else 0.20)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("broadcast_loop warning: %s", exc)
                await asyncio.sleep(0.05)

    def get_health_payload(self) -> Dict[str, Any]:
        rec = dict(self.recorder.status())
        rec["recorded_symbols"] = list(self.recorded_symbols)
        rec["pinned_symbols"] = self.ib_data.slots.pinned_symbols()
        return {
            "status": "ok",
            "app": "serve_bookmap",
            "port": int(os.environ.get("PORT", 8798)),
            "mode": self.app_mode,
            "active_symbol": self.active_symbol,
            "tab_symbols": sorted({info["symbol"] for info in self.ws_clients.values() if info.get("symbol")}),
            "exec_symbol": self.exec_symbol,
            "exec_choices": execution_symbol_choices(self.active_symbol),
            "active_data_source": self.active_data_source(),
            "active_exec_target": self.active_exec_target(),
            "uptime_sec": round(time.time() - self.started_ts, 1),
            "ibkr_config": self.ibkr_cfg.to_dict(),
            "ibkr_data": self.ib_data.status(),
            "ibkr_exec": self.ib_exec.status(),
            "schwab": self.schwab_data.status(),
            "recorder": rec,
            "risk": self.risk_cfg.to_dict(),
            "ws_clients": len(self.ws_clients),
            "replay": {
                "playing": self.replay_playing,
                "speed": self.replay_speed,
                "parquet_active": self.parquet_feed is not None,
                "parquet_path": str(self.parquet_feed.path) if self.parquet_feed else "",
            },
        }

    def get_state_payload(
        self,
        symbol: Optional[str] = None,
        exec_symbol: Optional[str] = None,
        group_ticks: Optional[int] = None,
    ) -> Dict[str, Any]:
        sym = (symbol or self.active_symbol).strip().upper().lstrip("/")
        choices = execution_symbol_choices(sym)
        if exec_symbol:
            esym = exec_symbol.strip().upper().lstrip("/")
        elif sym == self.active_symbol and self.exec_symbol in choices:
            esym = self.exec_symbol
        else:
            pref = self._preferred_exec_by_symbol.get(sym)
            esym = pref if pref in choices else sym
        book = self._ensure_book(sym)
        gt = int(group_ticks or (self.group_ticks if sym == self.active_symbol else book.spec.default_group_ticks))
        exec_spec = resolve_instrument(esym, venue_override=self.ibkr_cfg.equity_venue_override or None)
        if self.active_exec_target() == "ibkr":
            orders = [o.to_dict() for o in self.ib_exec.get_open_orders(esym)]
            positions = [p.to_dict() for p in self.ib_exec.get_all_positions()]
        else:
            orders = [o.to_dict() for o in self.sim_exec.get_open_orders(esym)]
            positions = [p.to_dict() for p in self.sim_exec.get_all_positions()]

        return {
            "symbol": sym,
            "exec_symbol": esym,
            "exec_instrument": exec_spec.to_dict(),
            "exec_choices": choices,
            "tape": self.detectors.get_tape_metrics(sym, book.spec),
            "group_ticks": gt,
            "instrument": book.spec.to_dict(),
            "health": self.get_health_payload(),
            "orders": orders,
            "positions": positions,
            "recent_events": [e.to_dict() for e in self.detectors.get_recent_events(sym, 40)],
            "staged_brackets": [s.to_dict() for s in self.staged_brackets.values()],
            "zones": book.zones,
            "zone_settings": self.zone_store.get_settings(sym),
            "zone_reactions": self.zone_reactions.get(sym, []),
            "zone_alerts": [e.to_dict() for e in self.zone_tracker.get_alert_history(sym, 100)],
            "backfill": book.get_backfill_payload(max_columns=600, max_trades=600),
            "sessions": self.recorder.list_sessions(),
            "port_presets": IBKR_PORT_PRESETS,
        }


runtime = BookmapRuntime()


async def _auto_connect_tws_live() -> None:
    """Connect automatically to IBKR TWS Live (127.0.0.1:7496) on server startup.

    Keeps live execution LOCKED (`risk_cfg.live_armed = False`) and falls back gracefully
    to `replay` mode if TWS is not running or refuses the connection.
    """
    runtime.ibkr_cfg.target = "tws_live"
    runtime.ibkr_cfg.port = 7496
    runtime.risk_cfg.live_armed = False
    try:
        ok_d, msg_d = await runtime.ib_data.connect()
        ok_e, msg_e = await runtime.ib_exec.connect()
        if not ok_d and not ok_e:
            logger.warning(
                "Auto-connect to TWS Live (%s:%s) skipped — staying in replay mode (%s)",
                runtime.ibkr_cfg.host,
                runtime.ibkr_cfg.resolve_port(),
                msg_d or msg_e,
            )
            runtime.app_mode = "replay"
            return
        runtime.app_mode = "ibkr"
        runtime.risk_cfg.live_armed = False
        if ok_d:
            max_slots = max(1, int(runtime.ib_data.slots.max_depth_slots))
            to_hydrate = [runtime.active_symbol] + [
                s for s in sorted(runtime.watched_symbols()) if s != runtime.active_symbol
            ]
            for sym in to_hydrate[:max_slots]:
                try:
                    await _hydrate_book_from_ibkr(sym)
                except Exception as exc:
                    logger.warning("Auto-connect hydrate warning for %s: %s", sym, exc)
        runtime._enqueue_immediate({"type": "health_update", "health": runtime.get_health_payload()})
        for ws, info in list(runtime.ws_clients.items()):
            sym = info.get("symbol") or runtime.active_symbol
            runtime._dirty_l2_syms.add(sym)
            try:
                await ws.send_text(json.dumps({
                    "type": "init_state",
                    "state": runtime.get_state_payload(
                        symbol=sym,
                        exec_symbol=info.get("exec_symbol"),
                        group_ticks=info.get("group_ticks"),
                        tab_id=info.get("tab_id"),
                    ),
                }))
            except Exception:
                pass
        logger.info(
            "Auto-connected to TWS Live (%s:%s) — data=%s exec=%s live_armed=%s",
            runtime.ibkr_cfg.host,
            runtime.ibkr_cfg.resolve_port(),
            ok_d,
            ok_e,
            runtime.risk_cfg.live_armed,
        )
    except Exception as exc:
        logger.warning("Auto-connect to TWS Live failed: %s — staying in replay mode", exc)
        runtime.app_mode = "replay"


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.start_background_tasks()
    if runtime.auto_connect_ibkr:
        runtime._tasks.append(asyncio.create_task(_auto_connect_tws_live()))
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
    runtime._dirty_l2_syms.update(runtime.books.keys())
    return JSONResponse({
        "status": "reloaded",
        "symbol": runtime.active_symbol,
        "books": len(runtime.books),
    })


@app.get("/api/state")
async def api_state(symbol: Optional[str] = None, tab_id: Optional[str] = None) -> JSONResponse:
    if symbol or tab_id:
        view = runtime.resolve_tab_view(tab_id, symbol=symbol)
        return JSONResponse(runtime.get_state_payload(
            symbol=view["symbol"],
            exec_symbol=view["exec_symbol"],
            group_ticks=view["group_ticks"],
        ))
    return JSONResponse(runtime.get_state_payload())


@app.get("/api/watchlists")
async def api_watchlists() -> JSONResponse:
    wl = load_watchlists()
    return JSONResponse({
        "watchlists": wl,
        "l1_quotes": runtime.l1_quotes,
        "named_watchlists": runtime.watchlist_store.list_watchlists(),
        "favorites_name": BOOKMAP_FAVORITES_NAME,
    })


@app.post("/api/watchlists/create")
async def api_watchlists_create(body: WatchlistCreateBody) -> JSONResponse:
    clean_name = body.name.strip()[:48]
    try:
        syms = runtime.watchlist_store.create_watchlist(clean_name, body.symbols)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse({
        "ok": True,
        "name": clean_name,
        "symbols": syms,
        "named_watchlists": runtime.watchlist_store.list_watchlists(),
        "favorites_name": BOOKMAP_FAVORITES_NAME,
    })


@app.post("/api/watchlists/delete")
async def api_watchlists_delete(body: WatchlistDeleteBody) -> JSONResponse:
    if not runtime.watchlist_store.delete_watchlist(body.name):
        return JSONResponse({"ok": False, "error": f"Watchlist '{body.name}' not found or read-only."}, status_code=400)
    return JSONResponse({
        "ok": True,
        "named_watchlists": runtime.watchlist_store.list_watchlists(),
        "favorites_name": BOOKMAP_FAVORITES_NAME,
    })


@app.post("/api/watchlists/symbol/add")
async def api_watchlists_symbol_add(body: WatchlistSymbolBody) -> JSONResponse:
    tokens = [tok for tok in re.split(r"[\s,]+", (body.symbol or "").strip()) if tok]
    if not tokens:
        return JSONResponse({"ok": False, "error": "Enter one or more ticker symbols."}, status_code=400)
    syms: List[str] = []
    try:
        for tok in tokens:
            syms = runtime.watchlist_store.add_symbol(body.name, tok)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse({
        "ok": True,
        "symbols": syms,
        "named_watchlists": runtime.watchlist_store.list_watchlists(),
        "favorites_name": BOOKMAP_FAVORITES_NAME,
    })


@app.post("/api/watchlists/symbol/remove")
async def api_watchlists_symbol_remove(body: WatchlistSymbolBody) -> JSONResponse:
    try:
        syms = runtime.watchlist_store.remove_symbol(body.name, body.symbol)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse({
        "ok": True,
        "symbols": syms,
        "named_watchlists": runtime.watchlist_store.list_watchlists(),
        "favorites_name": BOOKMAP_FAVORITES_NAME,
    })


@app.post("/api/watchlists/favorite/toggle")
async def api_watchlists_favorite_toggle(body: FavoriteToggleBody) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    if not sym:
        return JSONResponse({"ok": False, "error": "Symbol required."}, status_code=400)
    all_wl = runtime.watchlist_store.list_watchlists()
    fav_syms = list((all_wl.get(BOOKMAP_FAVORITES_NAME) or {}).get("symbols") or [])
    if sym in fav_syms:
        runtime.watchlist_store.remove_symbol(BOOKMAP_FAVORITES_NAME, sym)
        pinned = False
    else:
        runtime.watchlist_store.add_symbol(BOOKMAP_FAVORITES_NAME, sym)
        pinned = True
    return JSONResponse({
        "ok": True,
        "symbol": sym,
        "pinned": pinned,
        "named_watchlists": runtime.watchlist_store.list_watchlists(),
        "favorites_name": BOOKMAP_FAVORITES_NAME,
    })


@app.get("/api/schwab/status")
async def api_schwab_status() -> JSONResponse:
    return JSONResponse(runtime.schwab_data.status())


@app.post("/api/schwab/auth-url")
async def api_schwab_auth_url() -> JSONResponse:
    return JSONResponse({"auth_url": runtime.schwab_data.build_auth_url(), "configured": runtime.schwab_cfg.is_configured})


async def _hydrate_book_from_ibkr(sym: str) -> Tuple[bool, str]:
    ok_sub, sub_msg, resolved_spec = await runtime.ib_data.subscribe_symbol(sym)
    if not ok_sub:
        return False, sub_msg
    book = runtime._ensure_book(sym)
    if book.source in ("synthetic", "replay", "sim"):
        book.reset_session()
        runtime.detectors.reset_symbol(sym)
        runtime._pending_trades_by_sym.pop(sym, None)
    if resolved_spec is not None:
        book.spec = resolved_spec
        book.min_tick = resolved_spec.min_tick
        book.decimals = resolved_spec.price_decimals
    bf = await runtime.ib_data.backfill_symbol(sym)
    book.structural_levels.update(bf["levels"])
    if bf.get("bars_5m"):
        runtime.bars_5m_cache[sym] = bf["bars_5m"]
    if bf.get("bars_1h"):
        runtime.bars_1h_cache[sym] = bf["bars_1h"]
    if bf.get("bars_1d"):
        runtime.bars_1d_cache[sym] = bf["bars_1d"]
    runtime.refresh_zones(sym)
    bars_5m_seed = bf.get("bars_5m") or runtime.bars_5m_cache.get(sym) or []
    if not bars_5m_seed:
        try:
            from live_charts.bar_cache import load_bars_parquet
            bars_5m_seed = load_bars_parquet(sym, "5m")
        except Exception:
            bars_5m_seed = []
    if bars_5m_seed:
        cutoff_ts_s = int(min(t.ts_ns for t in bf["ticks"]) // 1_000_000_000) if bf["ticks"] else None
        book.seed_session_vwap_from_bars(bars_5m_seed, cutoff_ts_s=cutoff_ts_s)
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
    runtime._dirty_l2_syms.add(sym)
    return True, sub_msg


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
    if body.equity_depth_rows is not None:
        runtime.ibkr_cfg.equity_depth_rows = max(10, min(50, int(body.equity_depth_rows)))
        # Refresh active equity book depth & synthetic generator if in replay
        spec_cur = resolve_instrument(
            runtime.active_symbol,
            venue_override=runtime.ibkr_cfg.equity_venue_override or None,
            equity_depth_rows=runtime.ibkr_cfg.equity_depth_rows,
        )
        book_cur = runtime._ensure_book(runtime.active_symbol)
        book_cur.spec = spec_cur
        if runtime.active_symbol in runtime.synthetic_gens:
            runtime.synthetic_gens[runtime.active_symbol] = SyntheticFeedGenerator(spec_cur, depth_rows=spec_cur.num_rows)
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

    src = runtime.active_data_source(sym)
    if src == "ibkr" and runtime.ib_data.connected:
        ok_sub, sub_msg = await _hydrate_book_from_ibkr(sym)
        if not ok_sub:
            return JSONResponse({"ok": False, "error": sub_msg}, status_code=400)
    elif src == "schwab" and runtime.schwab_data.connected:
        await runtime.schwab_data.subscribe_equity_book(sym)

    view = runtime.set_tab_view(body.tab_id, sym, exec_symbol=body.exec_symbol, group_ticks=body.group_ticks)
    book = runtime._ensure_book(sym)
    if runtime.app_mode == "replay" and src == "replay" and len(book.heatmap_columns) < 10:
        runtime._preseed_synthetic(sym, steps=140)
    if book.last_price > 0:
        runtime._mirror_exec_market(sym, book.last_price, book.best_bid, book.best_ask)
    if runtime.recorder.enabled:
        runtime.recorder.save_metadata(runtime.build_recording_metadata())

    runtime._dirty_l2_syms.add(sym)
    runtime._enqueue_immediate({"type": "health_update", "health": runtime.get_health_payload()})
    return JSONResponse(runtime.get_state_payload(
        symbol=view["symbol"],
        exec_symbol=view["exec_symbol"],
        group_ticks=view["group_ticks"],
    ))


@app.post("/api/symbol/exec-target")
async def api_select_exec_symbol(body: ExecSymbolSelectRequest) -> JSONResponse:
    esym = body.exec_symbol.strip().upper().lstrip("/")
    if not esym:
        raise HTTPException(status_code=400, detail="exec_symbol required")
    if body.tab_id:
        base_view = runtime.resolve_tab_view(body.tab_id, symbol=body.symbol)
        view = runtime.set_tab_view(
            body.tab_id,
            base_view["symbol"],
            exec_symbol=esym,
            group_ticks=base_view["group_ticks"],
        )
        return JSONResponse(runtime.get_state_payload(
            symbol=view["symbol"],
            exec_symbol=view["exec_symbol"],
            group_ticks=view["group_ticks"],
        ))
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
        rec_sym = (body.symbol or runtime.resolve_tab_view(body.tab_id)["symbol"] or runtime.active_symbol).strip().upper().lstrip("/")
        open_tabs = sorted({str(info["symbol"]).upper().lstrip("/") for info in runtime.ws_clients.values() if info.get("symbol")})
        all_open = [rec_sym] + [s for s in open_tabs if s != rec_sym]
        max_slots = max(1, int(runtime.ib_data.slots.max_depth_slots))
        runtime.recorded_symbols = all_open[:max_slots]
        runtime.ib_data.slots.set_pinned(runtime.recorded_symbols)
        runtime.recorder.start(metadata=runtime.build_recording_metadata())
        runtime._enqueue_immediate({"type": "health_update", "health": runtime.get_health_payload()})
    elif act == "record_stop":
        runtime.recorder.stop()
        runtime.recorded_symbols = []
        runtime.ib_data.slots.set_pinned([])
        runtime._enqueue_immediate({"type": "health_update", "health": runtime.get_health_payload()})
    elif act == "reset_session":
        target_sym = (body.symbol or runtime.resolve_tab_view(body.tab_id)["symbol"] or runtime.active_symbol).strip().upper().lstrip("/")
        book = runtime._ensure_book(target_sym)
        book.reset_session()
        runtime.detectors.reset_symbol(target_sym)
        runtime._preseed_synthetic(target_sym, steps=120)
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
            min_qty=0,
        )
    return max(1, int(runtime.risk_cfg.default_fixed_qty))


@app.post("/api/order/place")
async def api_place_order(body: PlaceOrderBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    book = runtime.chart_book_for_exec_symbol(sym)
    spec = resolve_instrument(sym)
    lmt_px = quantize_price(body.limit_price, spec.min_tick) if body.limit_price is not None else None
    stp_px = quantize_price(body.stop_price, spec.min_tick) if body.stop_price is not None else None
    ref = lmt_px or stp_px or book.mid_price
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
            limit_price=lmt_px,
            stop_price=stp_px,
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
            limit_price=lmt_px,
            stop_price=stp_px,
            tif=eff_tif,
            adaptive=adaptive,
            override_fat_finger=eff_override,
        )
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "order": order.to_dict() if order else None})


def _resolve_default_stop_dist(spec: Any, explicit_pts: Optional[float] = None) -> float:
    """Resolve stop-loss distance in price points (shared across proxy pairs like NQ/NNQ)."""
    if explicit_pts is not None and float(explicit_pts) > 0:
        return max(spec.min_tick, float(explicit_pts))
    if runtime.risk_cfg.default_stop_pts and float(runtime.risk_cfg.default_stop_pts) > 0:
        return max(spec.min_tick, float(runtime.risk_cfg.default_stop_pts))
    default_stop_tks = runtime.risk_cfg.default_stop_ticks if spec.is_future else runtime.risk_cfg.default_equity_stop_ticks
    return max(spec.min_tick, default_stop_tks * spec.min_tick)


@app.post("/api/order/bracket")
async def api_place_bracket(body: PlaceBracketBody) -> JSONResponse:
    sym = (body.symbol or runtime.exec_symbol).upper()
    book = runtime.chart_book_for_exec_symbol(sym)
    spec = resolve_instrument(sym)
    is_buy = body.action.upper() == "BUY"
    entry_px = quantize_price(body.entry_price, spec.min_tick) if body.entry_price is not None else None
    raw_ref = entry_px if entry_px is not None else ((book.best_ask if is_buy else book.best_bid) or book.mid_price or spec.base_price)
    ref = quantize_price(raw_ref, spec.min_tick)
    stop_dist = _resolve_default_stop_dist(spec, body.stop_pts)
    stop_px = quantize_price(body.stop_price, spec.min_tick) if (body.stop_price and body.stop_price > 0) else quantize_price(
        ref - stop_dist if is_buy else ref + stop_dist, spec.min_tick
    )
    eff_dist = max(spec.min_tick, abs(ref - stop_px))
    tp1_px = quantize_price(body.tp1_price, spec.min_tick) if body.tp1_price is not None else quantize_price(
        ref + eff_dist * runtime.risk_cfg.default_tp1_r if is_buy else ref - eff_dist * runtime.risk_cfg.default_tp1_r,
        spec.min_tick,
    )
    tp2_px = quantize_price(body.tp2_price, spec.min_tick) if body.tp2_price is not None else quantize_price(
        ref + eff_dist * runtime.risk_cfg.default_tp2_r if is_buy else ref - eff_dist * runtime.risk_cfg.default_tp2_r,
        spec.min_tick,
    )
    qty = _resolve_qty(sym, body.qty, ref, stop_px)
    if qty < 1:
        unit_risk = eff_dist * spec.multiplier
        return JSONResponse(
            {
                "ok": False,
                "error": (
                    f"Risk budget ${runtime.risk_cfg.default_risk_dollars:.2f} is smaller than 1-unit stop risk "
                    f"(${unit_risk:.2f}/ct for {sym}). Tighten SL, raise $R, switch to a smaller contract, or use Fixed Qty."
                ),
            },
            status_code=400,
        )
    eff_tif = (body.tif or runtime.risk_cfg.default_tif or "DAY").upper()
    eff_override = bool(body.override_fat_finger or runtime.risk_cfg.override_fat_finger)
    req = BracketRequest(
        symbol=sym,
        action=body.action.upper(),
        qty=qty,
        entry_type=body.entry_type.upper(),
        entry_price=entry_px,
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
        new_order_type=body.new_order_type,
        override_fat_finger=body.override_fat_finger,
        client_id=body.client_id,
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
            new_order_type=item.new_order_type,
            override_fat_finger=item.override_fat_finger,
            client_id=item.client_id,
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
        ok, msg = await runtime.ib_exec.cancel_order(body.order_id, client_id=body.client_id)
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
    book = runtime.chart_book_for_exec_symbol(sym)
    exec_spec = resolve_instrument(sym)
    act = body.action.lower()
    use_ib = runtime.active_exec_target() == "ibkr"
    qty = int(body.qty or runtime.risk_cfg.default_fixed_qty or exec_spec.default_qty)

    async def _submit_entry(side: str, otype: str, price: Optional[float]) -> JSONResponse:
        spec = exec_spec
        is_buy = side == "BUY"
        entry_px = quantize_price(price, spec.min_tick) if price is not None else None
        raw_ref = entry_px if entry_px is not None else ((book.best_ask if is_buy else book.best_bid) or book.mid_price or spec.base_price)
        ref = quantize_price(raw_ref, spec.min_tick)
        if body.attach_bracket:
            stop_dist = _resolve_default_stop_dist(spec, body.stop_pts)
            stop_px = quantize_price(ref - stop_dist if is_buy else ref + stop_dist, spec.min_tick)
            eff_dist = max(spec.min_tick, abs(ref - stop_px))
            tp1_px = quantize_price(
                ref + eff_dist * runtime.risk_cfg.default_tp1_r if is_buy else ref - eff_dist * runtime.risk_cfg.default_tp1_r,
                spec.min_tick,
            )
            tp2_px = quantize_price(
                ref + eff_dist * runtime.risk_cfg.default_tp2_r if is_buy else ref - eff_dist * runtime.risk_cfg.default_tp2_r,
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
                entry_price=entry_px,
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
                sym, side, otype, qty, limit_price=entry_px, tif=eff_tif, adaptive=runtime.risk_cfg.adaptive_mode, override_fat_finger=eff_override
            )
        else:
            ok, msg, o = runtime.sim_exec.place_order(
                sym, side, otype, qty, limit_price=entry_px, tif=eff_tif, adaptive=runtime.risk_cfg.adaptive_mode, override_fat_finger=eff_override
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

    if act in ("scale_25", "scale_50", "scale_75", "scale_pct"):
        if act == "scale_pct":
            if body.pct is None:
                return JSONResponse({"ok": False, "error": "Close percent (pct) is required."}, status_code=400)
            pct_val = float(body.pct)
            if pct_val <= 0.0 or pct_val > 100.0:
                return JSONResponse({"ok": False, "error": f"Close percent must be between 1 and 100 (got {pct_val})."}, status_code=400)
        else:
            pct_val = {"scale_25": 25.0, "scale_50": 50.0, "scale_75": 75.0}[act]
        if use_ib:
            pos = next((p for p in runtime.ib_exec.get_all_positions() if p.symbol == sym), None)
            if not pos or pos.qty == 0:
                return JSONResponse({"ok": False, "error": f"No open position in {sym}."}, status_code=400)
            abs_q = abs(int(pos.qty))
            sq = abs_q if pct_val >= 100.0 else min(abs_q, max(1, int(round(abs_q * (pct_val / 100.0)))))
            opp = "SELL" if pos.qty > 0 else "BUY"
            rem_qty = max(0, abs_q - sq)
            ok, msg, o = await runtime.ib_exec.place_order(sym, opp, "MKT", sq, override_fat_finger=True)
            trimmed = await runtime.ib_exec.trim_exit_orders_to_qty(sym, rem_qty, opp) if ok else {"resized": 0, "cancelled": 0}
        else:
            ok, msg, sq, rem_qty, trimmed, o = runtime.sim_exec.scale_out_pct(sym, pct_val)
        return JSONResponse(
            {"ok": ok, "message": msg, "pct": pct_val, "qty": sq, "remaining_qty": rem_qty, "trimmed": trimmed, "order": o.to_dict() if o else None},
            status_code=200 if ok else 400,
        )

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
    stop_dist = _resolve_default_stop_dist(spec)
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
        min_qty=1,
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


# --- Per-Ticker Zones & Reaction Monitor Endpoints ---
@app.get("/api/zones")
async def api_zones_get(symbol: Optional[str] = None) -> JSONResponse:
    sym = (symbol or runtime.active_symbol).strip().upper().lstrip("/")
    runtime._ensure_book(sym)
    zones = runtime.refresh_zones(sym)
    return JSONResponse({
        "ok": True,
        "symbol": sym,
        "zones": zones,
        "settings": runtime.zone_store.get_settings(sym),
        "reactions": runtime.zone_reactions.get(sym, []),
    })


@app.post("/api/zones/add")
async def api_zones_add(body: ZoneAddRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    book = runtime._ensure_book(sym)
    try:
        zone = runtime.zone_store.add_zone(
            symbol=sym,
            label=body.label,
            low=body.low,
            high=body.high,
            color=body.color,
            alert=body.alert,
            min_tick=book.min_tick,
            tol_ticks=body.tol_ticks,
        )
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    zones = runtime.refresh_zones(sym)
    if runtime.recorder.enabled:
        runtime.recorder.save_metadata(runtime.build_recording_metadata())
    runtime._dirty_l2_syms.add(sym)
    return JSONResponse({"ok": True, "symbol": sym, "zone": zone, "zones": zones})


@app.post("/api/zones/update")
async def api_zones_update(body: ZoneUpdateRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    updated = runtime.zone_store.update_zone(sym, body.id, enabled=body.enabled, alert=body.alert)
    if not updated:
        return JSONResponse({"ok": False, "error": f"Zone '{body.id}' not found."}, status_code=404)
    zones = runtime.refresh_zones(sym)
    if runtime.recorder.enabled:
        runtime.recorder.save_metadata(runtime.build_recording_metadata())
    runtime._dirty_l2_syms.add(sym)
    return JSONResponse({"ok": True, "symbol": sym, "zone": updated, "zones": zones})


@app.post("/api/zones/remove")
async def api_zones_remove(body: ZoneRemoveRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    ok = runtime.zone_store.remove_zone(sym, body.id)
    zones = runtime.refresh_zones(sym)
    if runtime.recorder.enabled:
        runtime.recorder.save_metadata(runtime.build_recording_metadata())
    runtime._dirty_l2_syms.add(sym)
    return JSONResponse({"ok": ok, "symbol": sym, "zones": zones})


@app.post("/api/zones/settings")
async def api_zones_settings(body: ZoneSettingsRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    settings = runtime.zone_store.update_settings(
        sym,
        show_daily_mas=body.show_daily_mas,
        show_hourly_mas=body.show_hourly_mas,
        show_4h_mas=body.show_4h_mas,
        show_intraday_mas=body.show_intraday_mas,
        show_drendel_gaps=body.show_drendel_gaps,
        show_trendlab_pivots=body.show_trendlab_pivots,
        zone_tol_ticks=body.zone_tol_ticks,
    )
    zones = runtime.refresh_zones(sym)
    if runtime.recorder.enabled:
        runtime.recorder.save_metadata(runtime.build_recording_metadata())
    runtime._dirty_l2_syms.add(sym)
    return JSONResponse({"ok": True, "symbol": sym, "settings": settings, "zones": zones})


@app.get("/api/zones/alerts")
async def api_zones_alerts(symbol: Optional[str] = None, limit: int = 100) -> JSONResponse:
    sym = (symbol or runtime.active_symbol).strip().upper().lstrip("/")
    alerts = [e.to_dict() for e in runtime.zone_tracker.get_alert_history(sym, limit)]
    return JSONResponse({"ok": True, "symbol": sym, "zone_alerts": alerts})


@app.post("/api/zones/alerts/clear")
async def api_zones_alerts_clear(body: Optional[Dict[str, Any]] = None) -> JSONResponse:
    raw_sym = (body or {}).get("symbol") if isinstance(body, dict) else None
    sym = (str(raw_sym) if raw_sym else runtime.active_symbol).strip().upper().lstrip("/")
    runtime.zone_tracker.clear_alert_history(sym)
    return JSONResponse({"ok": True, "symbol": sym, "zone_alerts": []})


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket, tab_id: Optional[str] = None, symbol: Optional[str] = None) -> None:
    await ws.accept()
    effective_tab_id = tab_id
    if effective_tab_id and any(info.get("tab_id") == effective_tab_id for info in runtime.ws_clients.values()):
        effective_tab_id = f"{effective_tab_id}_{id(ws)}"
    clean_sym = symbol.strip().upper().lstrip("/") if symbol else None
    if clean_sym:
        src = runtime.active_data_source(clean_sym)
        if src == "ibkr" and runtime.ib_data.connected:
            ok_sub, sub_msg = await _hydrate_book_from_ibkr(clean_sym)
            if not ok_sub:
                await ws.send_text(json.dumps({"type": "diagnostic", "level": "warn", "code": -1, "message": sub_msg}))
                clean_sym = None
        elif src == "schwab" and runtime.schwab_data.connected:
            await runtime.schwab_data.subscribe_equity_book(clean_sym)
        if clean_sym:
            book = runtime._ensure_book(clean_sym)
            if runtime.app_mode == "replay" and src == "replay" and len(book.heatmap_columns) < 10:
                runtime._preseed_synthetic(clean_sym, steps=140)
            view = runtime.set_tab_view(effective_tab_id, clean_sym)
        else:
            view = runtime.resolve_tab_view(tab_id)
    else:
        view = runtime.resolve_tab_view(tab_id)
    runtime.ws_clients[ws] = {
        "tab_id": effective_tab_id,
        "symbol": view["symbol"],
        "exec_symbol": view["exec_symbol"],
        "group_ticks": view["group_ticks"],
        "zones_ver": -1,
    }
    try:
        # Send initial state hydration immediately for this tab's symbol
        await ws.send_text(json.dumps({
            "type": "init_state",
            "state": runtime.get_state_payload(
                symbol=view["symbol"],
                exec_symbol=view["exec_symbol"],
                group_ticks=view["group_ticks"],
            ),
        }))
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
        runtime.ws_clients.pop(ws, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Bookmap Order-Flow, DOM & IBKR Execution Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8798)))
    parser.add_argument("--no-auto-connect", action="store_true", help="Do not auto-connect to TWS Live on startup")
    args = parser.parse_args()
    os.environ["PORT"] = str(args.port)
    runtime.auto_connect_ibkr = (not args.no_auto_connect) and (
        os.environ.get("BOOKMAP_AUTO_CONNECT", "1").strip().lower() not in ("0", "false", "no")
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
