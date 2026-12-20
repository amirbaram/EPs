#!/usr/bin/env python3
"""serve_live_charts.py — Live Watchlist, Multi-Timeframe Charts & DAS Execution Studio (Port 8799).

Architecture:
- Live quotes & multi-timeframe candles via IBKR dedicated read-only socket (`clientId=322`,
  up to 100 concurrent L1 lines + `OVERNIGHT` weekend equity quotes) with local Parquet cache.
- Plug-in Charles Schwab / TOS adapter status & OAuth hook (`bookmap.schwab_data_client`) ready
  whenever US Developer Portal credentials are added to `.env`.
- DAS Trader-style order entry & chart control via IBKR Exec (`clientId=321`) or offline Sim
  engine sharing `PreTradeRiskGuard` (equalized-risk click-stop sizing, notional cap, `%` equity
  fat-finger guard, far-order override, split brackets, `25%/50%/75%` scale-outs, `BE`,
  `Trail Prior Bar`, `ERL`/`EPD`/`GTC`/`DAY`, and `OVERNIGHT` ATS routing).
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Set

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from bookmap.config import (
    IBKRConfig,
    IBKR_PORT_PRESETS,
    RiskConfig,
    SchwabConfig,
    compute_risk_qty,
    quantize_price,
    resolve_instrument,
)
from bookmap.eps_levels import load_eps_structural_levels
from bookmap.ib_exec_client import IBExecClient
from bookmap.protocol import BracketRequest, OrderModifyRequest, OrderState, PositionState
from bookmap.replay_engine import SimExecutionEngine
from bookmap.schwab_data_client import SchwabDataClient
from live_charts.alerts_engine import AlertsEngine
from live_charts.bar_cache import (
    BarSeries,
    TIMEFRAMES,
    compute_avwap_series,
    compute_bar_levels,
    compute_overlays,
    generate_synthetic_bars,
    load_bars_parquet,
    load_local_daily_bars,
    normalize_tf,
)
from live_charts.ib_watchlist_client import DEFAULT_L1_LINES, IBWatchlistClient, MAX_IBKR_L1_LINES
from live_charts.indicator_store import IndicatorStore
from live_charts.rvol_engine import TimeMatchedRvolEngine
from live_charts.watchlist_store import WatchlistStore

logger = logging.getLogger("serve_live_charts")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "live_charts" / "static"


# --- Request Models ---
class ConnectRequest(BaseModel):
    mode: str = "replay"  # replay | ibkr
    ibkr_target: str = "tws_paper"  # tws_paper | gateway_paper | tws_live | gateway_live | custom
    ibkr_host: str = "127.0.0.1"
    ibkr_port: Optional[int] = None
    use_overnight: bool = True
    max_l1_lines: Optional[int] = None


class AlertRuleRequest(BaseModel):
    id: Optional[str] = None
    name: str = ""
    enabled: bool = True
    scope: str = "active"
    condition: str = "rvol_above"
    ma_period: str = "ema21"
    ma_type: str = "ema"
    ma_len: int = 21
    threshold: float = 2.5
    cooldown_sec: int = 300
    sound: bool = True
    auto_stream: bool = True


class IndicatorConfigRequest(BaseModel):
    ma_configs: Optional[List[Dict[str, Any]]] = None
    show_vwap: Optional[bool] = None
    show_levels: Optional[bool] = None
    show_owl_volume: Optional[bool] = None
    show_bid_ask: Optional[bool] = None


class AvwapAddRequest(BaseModel):
    symbol: Optional[str] = None
    anchor_ts: int
    label: str = ""
    color: Optional[str] = None


class AvwapRemoveRequest(BaseModel):
    symbol: Optional[str] = None
    id: str


class AvwapClearRequest(BaseModel):
    symbol: Optional[str] = None


class StreamConfigRequest(BaseModel):
    streamed_watchlists: Optional[List[str]] = None
    max_l1_lines: Optional[int] = None


class AlertToggleRequest(BaseModel):
    id: str
    enabled: Optional[bool] = None


class AlertDeleteRequest(BaseModel):
    id: str


class AlertTestRequest(BaseModel):
    symbol: Optional[str] = None


class WatchlistSelectRequest(BaseModel):
    name: str


class WatchlistEditRequest(BaseModel):
    action: str  # add | remove | create | delete
    name: str
    symbol: Optional[str] = None
    symbols: Optional[List[str]] = None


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
    default_tif: Optional[str] = None
    allow_outside_rth: Optional[bool] = None
    equity_overnight_routing: Optional[bool] = None
    split_bracket: Optional[bool] = None
    auto_breakeven_on_tp1: Optional[bool] = None


class ArmLiveRequest(BaseModel):
    armed: bool
    confirmation: str = ""


class DasEntryRequest(BaseModel):
    symbol: Optional[str] = None
    action: str = "BUY"
    entry_mode: str = "ask_plus"  # ask_plus | bid_minus | mid | lmt | mkt
    offset: float = 0.05
    entry_price: Optional[float] = None
    stop_price: Optional[float] = None
    tp1_price: Optional[float] = None
    tp2_price: Optional[float] = None
    qty: Optional[int] = None
    attach_bracket: bool = True
    split_bracket: Optional[bool] = None
    tif: Optional[str] = None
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


class ActionBody(BaseModel):
    symbol: Optional[str] = None
    action: str  # scale_25 | scale_50 | scale_75 | breakeven | trail_prior_bar | cancel_all | flatten


class LiveChartsRuntime:
    """Owns watchlists, multi-TF bar cache, live quotes, IBKR/Sim execution, and WS fan-out."""

    def __init__(self) -> None:
        self.ibkr_cfg = IBKRConfig(target="tws_paper", port=7497, exec_client_id=321, data_client_id=322)
        self.schwab_cfg = SchwabConfig()
        self.risk_cfg = RiskConfig()

        self.store = WatchlistStore()
        self.indicators = IndicatorStore()
        self.rvol_engine = TimeMatchedRvolEngine()
        self.alerts = AlertsEngine(rvol_engine=self.rvol_engine)
        self.active_watchlist: str = "Weekend / Overnight"
        self.active_symbol: str = "NVDA"
        self.active_tf: str = "5m"
        self.use_rth: bool = False
        self.use_overnight: bool = True
        self.app_mode: str = "replay"  # replay | ibkr
        self.started_ts: float = time.time()

        self.quotes: Dict[str, Dict[str, Any]] = {}
        self.series_map: Dict[str, BarSeries] = {}
        self.levels_map: Dict[str, Dict[str, float]] = {}

        self.ws_clients: Set[WebSocket] = set()
        self._immediate_queue: "asyncio.Queue[Dict[str, Any]]" = asyncio.Queue(maxsize=2000)
        self._dirty_quotes: bool = False
        self._dirty_bar: bool = False
        self._sim_rng = random.Random(42)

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
        self.ib_data = IBWatchlistClient(
            config=self.ibkr_cfg,
            on_quote=self._on_live_quote,
            on_diagnostic=self._on_diagnostic,
        )
        self.ib_data.max_lines = self.store.max_l1_lines
        self.schwab_data = SchwabDataClient(config=self.schwab_cfg)

        self._tasks: List[asyncio.Task] = []
        self._stream_sync_task: Optional[asyncio.Task] = None
        plan = self.store.compute_stream_plan(self.active_watchlist, self.active_symbol)
        self._seed_sim_watchlist(plan["active_symbols"])
        self._ensure_series(self.active_symbol, self.active_tf)

    def current_stream_plan(self) -> Dict[str, Any]:
        return self.store.compute_stream_plan(self.active_watchlist, self.active_symbol)

    def schedule_stream_sync(self) -> Dict[str, Any]:
        """Reconcile IBKR or Sim streaming pool in the background without blocking HTTP calls."""
        plan = self.current_stream_plan()
        self.ib_data.max_lines = plan["max_l1_lines"]
        if self.app_mode == "ibkr" and self.ib_data.connected:
            async def _runner() -> None:
                try:
                    await self.ib_data.subscribe_watchlist(plan["active_symbols"], use_overnight=self.use_overnight)
                except Exception as exc:
                    logger.warning("stream_sync warning: %s", exc)
                finally:
                    self._enqueue_immediate({
                        "type": "health_update",
                        "health": self.get_health_payload(),
                        "stream_plan": self.current_stream_plan(),
                    })
            if self._stream_sync_task and not self._stream_sync_task.done():
                self._stream_sync_task.cancel()
            self._stream_sync_task = asyncio.create_task(_runner())
        else:
            self._seed_sim_watchlist(plan["active_symbols"])
            self._enqueue_immediate({
                "type": "health_update",
                "health": self.get_health_payload(),
                "stream_plan": plan,
            })
        return plan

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
        self._enqueue_immediate({"type": "diagnostic", **diag, "message": f"EXEC: {diag.get('message', '')}"})

    def _on_live_quote(self, q: Dict[str, Any]) -> None:
        sym = str(q.get("symbol", "")).upper()
        if not sym:
            return
        try:
            wl_map = self.store.watchlist_symbol_sets()
            active_syms = wl_map.get(self.active_watchlist, set())
            live_vwap: Optional[float] = None
            live_avwaps: List[tuple] = []
            if sym == self.active_symbol:
                ser = self.series_map.get(f"{sym}:{self.active_tf}")
                if ser and ser.bars and self.active_tf not in ("1D", "1W"):
                    spec = resolve_instrument(sym)
                    ov = compute_overlays(ser.bars[-120:], is_future=spec.is_future, tf=self.active_tf, ma_configs=[])
                    if ov["vwap"]:
                        live_vwap = float(ov["vwap"][-1]["value"])
                if ser and ser.bars:
                    for av in self.indicators.get_avwaps(sym):
                        pts = compute_avwap_series(ser.bars, int(av["anchor_ts"]))
                        if pts:
                            live_avwaps.append((av["label"], float(pts[-1]["value"])))
            for ev in self.alerts.evaluate_quote(
                q,
                active_watchlist_syms=active_syms,
                watchlist_map=wl_map,
                live_vwap=live_vwap,
                live_avwaps=live_avwaps,
            ):
                self._enqueue_immediate({"type": "alert_triggered", "alert": ev})
        except Exception:
            pass
        self.quotes[sym] = q
        bid = float(q.get("bid", 0.0) or 0.0)
        ask = float(q.get("ask", 0.0) or 0.0)
        last = float(q.get("last", 0.0) or 0.0)
        vol_delta = float(q.get("vol_delta", 0.0) or 0.0)
        ref = last if last > 0 else (0.5 * (bid + ask) if (bid > 0 and ask > 0) else 0.0)
        if ref > 0:
            self.ib_exec.update_market_ref(sym, ref, bid, ask)
            if sym == self.active_symbol:
                key = f"{sym}:{self.active_tf}"
                ser = self.series_map.get(key)
                if ser and (last > 0 or vol_delta > 0):
                    ser.update_live_tick(last if last > 0 else ref, vol_delta)
                    self._dirty_bar = True
        self._dirty_quotes = True

    def _seed_sim_watchlist(self, symbols: List[str]) -> None:
        for sym in symbols[:MAX_IBKR_L1_LINES]:
            spec = resolve_instrument(sym)
            ser = self._ensure_series(sym, self.active_tf)
            last_bar = ser.bars[-1] if ser.bars else None
            ref = float(last_bar["close"]) if last_bar else float(spec.base_price)
            prev_close = float(ser.bars[max(0, len(ser.bars) - 25)]["close"]) if len(ser.bars) > 2 else ref
            half_sprd = spec.min_tick * (1.0 if spec.is_future else 1.0)
            bid = quantize_price(ref - half_sprd, spec.min_tick)
            ask = quantize_price(ref + half_sprd, spec.min_tick)
            pct = ((ref - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            self.quotes[sym] = {
                "symbol": sym,
                "bid": bid,
                "ask": ask,
                "bid_size": float(self._sim_rng.randint(8, 120)),
                "ask_size": float(self._sim_rng.randint(8, 120)),
                "last": ref,
                "close": prev_close,
                "high": max(float(b["high"]) for b in ser.bars[-25:]) if ser.bars else ref,
                "low": min(float(b["low"]) for b in ser.bars[-25:]) if ser.bars else ref,
                "volume": round(sum(float(b["volume"]) for b in ser.bars[-25:]), 0) if ser.bars else 0.0,
                "pct_chg": round(pct, 2),
                "venue": "SIM",
                "ts_ns": time.time_ns(),
            }
            self.sim_exec.update_market(sym, ref, bid, ask)

    def _ensure_series(self, symbol: str, tf: str) -> BarSeries:
        sym = symbol.upper().lstrip("/")
        norm_tf = normalize_tf(tf)
        key = f"{sym}:{norm_tf}"
        if key not in self.series_map:
            spec = resolve_instrument(sym)
            bars = load_bars_parquet(sym, norm_tf) if self.app_mode == "ibkr" else []
            if not bars and self.app_mode == "replay":
                bars = generate_synthetic_bars(spec, norm_tf, count=220)
            self.series_map[key] = BarSeries(sym, norm_tf, spec.min_tick, bars)
        if sym not in self.levels_map:
            try:
                self.levels_map[sym] = load_eps_structural_levels(sym)
            except Exception:
                self.levels_map[sym] = {}
        return self.series_map[key]

    def active_exec_target(self) -> str:
        return "ibkr" if self.ib_exec.connected else "sim"

    def active_data_source(self) -> str:
        if self.app_mode == "ibkr" and self.ib_data.connected:
            return "ibkr"
        return "replay"

    def get_health_payload(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "app": "serve_live_charts",
            "port": int(os.environ.get("PORT", 8799)),
            "mode": self.app_mode,
            "active_watchlist": self.active_watchlist,
            "active_symbol": self.active_symbol,
            "active_tf": self.active_tf,
            "use_rth": self.use_rth,
            "use_overnight": self.use_overnight,
            "active_data_source": self.active_data_source(),
            "active_exec_target": self.active_exec_target(),
            "uptime_sec": round(time.time() - self.started_ts, 1),
            "ibkr_config": self.ibkr_cfg.to_dict(),
            "ibkr_data": self.ib_data.status(),
            "ibkr_exec": self.ib_exec.status(),
            "schwab": self.schwab_data.status(),
            "risk": self.risk_cfg.to_dict(),
            "ws_clients": len(self.ws_clients),
            "timeframes": list(TIMEFRAMES),
        }

    def get_bars_payload(self, symbol: str, tf: str) -> Dict[str, Any]:
        sym = symbol.upper().lstrip("/")
        norm_tf = normalize_tf(tf)
        spec = resolve_instrument(sym)
        ser = self._ensure_series(sym, norm_tf)
        bars = list(ser.bars[-2500:])
        # Supplement daily/weekly with deep local EPs history when IBKR/Sim is sparse
        if norm_tf in ("1D", "1W") and len(bars) < 260 and not spec.is_future:
            local_bars = load_local_daily_bars(sym, tf=norm_tf, limit=1250)
            if len(local_bars) > len(bars):
                bars = local_bars
                ser.bars = local_bars
        derived_lvls = compute_bar_levels(bars, is_future=spec.is_future)
        eps_lvls = dict(self.levels_map.get(sym, {}))
        merged_lvls = {**derived_lvls, **eps_lvls}
        # Prefer session-derived HOD/LOD and ensure futures always have PDH/PDL/PDC
        for k in ("HOD", "LOD"):
            if k in derived_lvls:
                merged_lvls[k] = derived_lvls[k]
        ind_cfg = self.indicators.get_config()
        sym_avwaps = self.indicators.get_avwaps(sym)
        return {
            "symbol": sym,
            "tf": norm_tf,
            "instrument": spec.to_dict(),
            "bars": bars,
            "overlays": compute_overlays(
                bars,
                is_future=spec.is_future,
                tf=norm_tf,
                ma_configs=ind_cfg["ma_configs"],
                anchored_vwaps=sym_avwaps,
            ),
            "levels": merged_lvls,
            "indicator_config": ind_cfg,
            "avwaps": sym_avwaps,
        }

    def get_state_payload(self) -> Dict[str, Any]:
        syms = self.store.get_symbols(self.active_watchlist)
        plan = self.current_stream_plan()
        quote_syms = set(syms) | set(plan["active_symbols"])
        if self.active_exec_target() == "ibkr":
            orders = [o.to_dict() for o in self.ib_exec.get_open_orders(self.active_symbol)]
            positions = [p.to_dict() for p in self.ib_exec.get_all_positions()]
        else:
            orders = [o.to_dict() for o in self.sim_exec.get_open_orders(self.active_symbol)]
            positions = [p.to_dict() for p in self.sim_exec.get_all_positions()]

        return {
            "symbol": self.active_symbol,
            "tf": self.active_tf,
            "active_watchlist": self.active_watchlist,
            "watchlists": self.store.list_watchlists(),
            "watchlist_symbols": syms,
            "stream_plan": plan,
            "quotes": {s: self.quotes[s] for s in quote_syms if s in self.quotes},
            "chart": self.get_bars_payload(self.active_symbol, self.active_tf),
            "orders": orders,
            "positions": positions,
            "alerts": {"rules": self.alerts.list_rules(), "events": self.alerts.list_events()},
            "indicators": self.indicators.get_config(),
            "health": self.get_health_payload(),
            "port_presets": IBKR_PORT_PRESETS,
        }

    async def start_background_tasks(self) -> None:
        self._tasks = [
            asyncio.create_task(self._sim_tick_loop()),
            asyncio.create_task(self._broadcast_loop()),
            asyncio.create_task(self._tws_sync_loop()),
        ]

    async def stop_background_tasks(self) -> None:
        for t in self._tasks:
            t.cancel()
        self._tasks.clear()
        await self.ib_data.disconnect()
        await self.ib_exec.disconnect()

    async def _sim_tick_loop(self) -> None:
        while True:
            try:
                if self.app_mode == "replay":
                    plan = self.current_stream_plan()
                    wl_map = self.store.watchlist_symbol_sets()
                    active_syms = wl_map.get(self.active_watchlist, set())
                    step_syms = list(plan["active_symbols"])[:40]
                    if self.active_symbol not in step_syms:
                        step_syms.append(self.active_symbol)
                    for sym in step_syms:
                        spec = resolve_instrument(sym)
                        q = self.quotes.get(sym)
                        if not q:
                            continue
                        last = float(q["last"] or spec.base_price)
                        delta = self._sim_rng.gauss(0.0, spec.min_tick * (1.2 if spec.is_future else 2.2))
                        new_last = max(spec.min_tick * 5, quantize_price(last + delta, spec.min_tick))
                        half_sprd = spec.min_tick
                        bid = quantize_price(new_last - half_sprd, spec.min_tick)
                        ask = quantize_price(new_last + half_sprd, spec.min_tick)
                        vol_inc = float(self._sim_rng.randint(1, 20) if spec.is_future else self._sim_rng.randint(10, 400))
                        close = float(q.get("close") or new_last)
                        pct = ((new_last - close) / close * 100.0) if close > 0 else 0.0
                        q["bid"] = bid
                        q["ask"] = ask
                        q["bid_size"] = float(self._sim_rng.randint(5, 140))
                        q["ask_size"] = float(self._sim_rng.randint(5, 140))
                        q["last"] = new_last
                        q["high"] = max(float(q.get("high") or new_last), new_last)
                        q["low"] = min(float(q.get("low") or new_last), new_last)
                        q["volume"] = round(float(q.get("volume") or 0.0) + vol_inc, 0)
                        q["pct_chg"] = round(pct, 2)
                        q["ts_ns"] = time.time_ns()
                        try:
                            for ev in self.alerts.evaluate_quote(q, active_watchlist_syms=active_syms, watchlist_map=wl_map):
                                self._enqueue_immediate({"type": "alert_triggered", "alert": ev})
                        except Exception:
                            pass
                        self.sim_exec.update_market(sym, new_last, bid, ask)
                        if sym == self.active_symbol:
                            ser = self._ensure_series(sym, self.active_tf)
                            ser.update_live_tick(new_last, vol_inc)
                            self._dirty_bar = True
                    self._dirty_quotes = True
                    await asyncio.sleep(0.35)
                else:
                    await asyncio.sleep(0.2)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("sim_tick_loop warning: %s", exc)
                await asyncio.sleep(0.5)

    async def _tws_sync_loop(self) -> None:
        last_sig: Optional[tuple] = None
        while True:
            try:
                if self.ib_exec.connected:
                    orders = await self.ib_exec.sync_open_orders(self.active_symbol)
                    positions = self.ib_exec.get_all_positions()
                    sig = (
                        self.active_symbol,
                        tuple((o.order_id, o.status, o.limit_price, o.stop_price, o.qty) for o in sorted(orders, key=lambda x: x.order_id)),
                        tuple((p.symbol, p.qty, round(p.avg_cost, 4)) for p in sorted(positions, key=lambda x: x.symbol)),
                    )
                    if sig != last_sig:
                        last_sig = sig
                        self._enqueue_immediate({
                            "type": "orders_sync",
                            "symbol": self.active_symbol,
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
        last_pub = 0.0
        while True:
            try:
                flushed = 0
                while not self._immediate_queue.empty() and flushed < 64:
                    await self._broadcast_json(self._immediate_queue.get_nowait())
                    flushed += 1

                now = time.monotonic()
                if (now - last_pub) >= 0.12 and (self._dirty_quotes or self._dirty_bar):
                    last_pub = now
                    self._dirty_quotes = False
                    include_bar = self._dirty_bar
                    self._dirty_bar = False
                    plan = self.current_stream_plan()
                    wl_syms = set(self.store.get_symbols(self.active_watchlist)) | set(plan["active_symbols"])
                    payload: Dict[str, Any] = {
                        "type": "live_tick",
                        "symbol": self.active_symbol,
                        "tf": self.active_tf,
                        "quotes": {s: self.quotes[s] for s in wl_syms if s in self.quotes},
                    }
                    if include_bar:
                        ser = self._ensure_series(self.active_symbol, self.active_tf)
                        if ser.bars:
                            payload["bar"] = ser.bars[-1]
                    await self._broadcast_json(payload)
                await asyncio.sleep(0.03)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("broadcast_loop warning: %s", exc)
                await asyncio.sleep(0.1)


runtime = LiveChartsRuntime()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await runtime.start_background_tasks()
    try:
        yield
    finally:
        await runtime.stop_background_tasks()


app = FastAPI(title="Live Watchlist, Multi-TF Charts & DAS Execution Studio", version="1.0.0", lifespan=lifespan)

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
    runtime.levels_map.clear()
    runtime._ensure_series(runtime.active_symbol, runtime.active_tf)
    return JSONResponse({"status": "reloaded", "port": 8799, "symbol": runtime.active_symbol})


@app.get("/api/state")
async def api_state() -> JSONResponse:
    return JSONResponse(runtime.get_state_payload())


@app.get("/api/watchlists")
async def api_watchlists() -> JSONResponse:
    return JSONResponse({"watchlists": runtime.store.list_watchlists(), "active": runtime.active_watchlist})


@app.post("/api/watchlist/select")
async def api_watchlist_select(body: WatchlistSelectRequest) -> JSONResponse:
    """Instant non-blocking watchlist switch — stream sync runs in background."""
    all_wl = runtime.store.list_watchlists()
    if body.name not in all_wl:
        raise HTTPException(status_code=404, detail=f"Watchlist '{body.name}' not found")
    runtime.active_watchlist = body.name
    syms = runtime.store.get_symbols(body.name)
    if syms and runtime.active_symbol not in syms:
        runtime.active_symbol = syms[0]
    if runtime.app_mode != "ibkr" or not runtime.ib_data.connected:
        runtime._seed_sim_watchlist(syms)
    runtime.schedule_stream_sync()
    return JSONResponse(runtime.get_state_payload())


@app.post("/api/watchlist/edit")
async def api_watchlist_edit(body: WatchlistEditRequest) -> JSONResponse:
    try:
        act = body.action.lower()
        if act == "create":
            runtime.store.create_watchlist(body.name, body.symbols or [])
            runtime.active_watchlist = body.name.strip()
        elif act == "delete":
            runtime.store.delete_watchlist(body.name)
            if runtime.active_watchlist == body.name:
                runtime.active_watchlist = "Weekend / Overnight"
        elif act == "add" and body.symbol:
            runtime.store.add_symbol(body.name, body.symbol)
            if runtime.app_mode != "ibkr" or not runtime.ib_data.connected:
                runtime._seed_sim_watchlist([body.symbol.upper()])
        elif act == "remove" and body.symbol:
            runtime.store.remove_symbol(body.name, body.symbol)
        else:
            raise ValueError(f"Invalid watchlist action: {body.action}")
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    runtime.schedule_stream_sync()
    return JSONResponse({"ok": True, **runtime.get_state_payload()})


@app.get("/api/stream/config")
async def api_stream_config_get() -> JSONResponse:
    return JSONResponse({"ok": True, "stream_plan": runtime.current_stream_plan(), "health": runtime.get_health_payload()})


@app.post("/api/stream/config")
async def api_stream_config_post(body: StreamConfigRequest) -> JSONResponse:
    runtime.store.set_stream_config(streamed_watchlists=body.streamed_watchlists, max_l1_lines=body.max_l1_lines)
    plan = runtime.schedule_stream_sync()
    return JSONResponse({"ok": True, "stream_plan": plan, "health": runtime.get_health_payload()})


@app.get("/api/bars")
async def api_bars(symbol: str = "NVDA", tf: str = "5m", use_rth: bool = False, use_overnight: Optional[bool] = None) -> JSONResponse:
    sym = symbol.strip().upper().lstrip("/")
    norm_tf = normalize_tf(tf)
    runtime.active_symbol = sym
    runtime.active_tf = norm_tf
    runtime.use_rth = bool(use_rth)
    if use_overnight is not None:
        changed_ovn = (bool(use_overnight) != runtime.use_overnight)
        runtime.use_overnight = bool(use_overnight)
        if changed_ovn and runtime.app_mode == "ibkr" and runtime.ib_data.connected:
            runtime.schedule_stream_sync()

    if runtime.app_mode == "ibkr" and runtime.ib_data.connected:
        bars = await runtime.ib_data.fetch_bars(sym, norm_tf, runtime.use_rth, runtime.use_overnight)
        spec = resolve_instrument(sym)
        if bars:
            runtime.series_map[f"{sym}:{norm_tf}"] = BarSeries(sym, norm_tf, spec.min_tick, bars)
        else:
            cached = load_bars_parquet(sym, norm_tf)
            runtime.series_map[f"{sym}:{norm_tf}"] = BarSeries(sym, norm_tf, spec.min_tick, cached)
    else:
        runtime._seed_sim_watchlist([sym])
        runtime._ensure_series(sym, norm_tf)

    payload = runtime.get_bars_payload(sym, norm_tf)
    payload["health"] = runtime.get_health_payload()
    if runtime.active_exec_target() == "ibkr":
        payload["orders"] = [o.to_dict() for o in runtime.ib_exec.get_open_orders(sym)]
    else:
        payload["orders"] = [o.to_dict() for o in runtime.sim_exec.get_open_orders(sym)]
    payload["positions"] = [p.to_dict() for p in (runtime.ib_exec.get_all_positions() if runtime.active_exec_target() == "ibkr" else runtime.sim_exec.get_all_positions())]
    payload["quote"] = runtime.quotes.get(sym)
    return JSONResponse(payload)


@app.post("/api/connection/connect")
async def api_connect(body: ConnectRequest) -> JSONResponse:
    prev_host = runtime.ibkr_cfg.host
    prev_port = runtime.ibkr_cfg.resolve_port()
    runtime.ibkr_cfg.host = body.ibkr_host
    runtime.ibkr_cfg.target = body.ibkr_target
    if body.ibkr_port is not None:
        runtime.ibkr_cfg.port = int(body.ibkr_port)
    new_port = runtime.ibkr_cfg.resolve_port()
    runtime.use_overnight = bool(body.use_overnight)
    if body.max_l1_lines is not None:
        runtime.store.set_stream_config(max_l1_lines=body.max_l1_lines)
        runtime.ib_data.max_lines = runtime.store.max_l1_lines
    elif runtime.ib_data.max_lines <= 0:
        runtime.ib_data.max_lines = DEFAULT_L1_LINES

    if body.mode == "ibkr" and (prev_host != body.ibkr_host or prev_port != new_port):
        if runtime.ib_data.connected:
            await runtime.ib_data.disconnect()
        if runtime.ib_exec.connected:
            await runtime.ib_exec.disconnect()

    if body.mode == "ibkr":
        ok_d, msg_d = await runtime.ib_data.connect()
        ok_e, msg_e = await runtime.ib_exec.connect()
        if not ok_d and not ok_e:
            runtime.app_mode = "replay"
            return JSONResponse(
                {
                    "ok": False,
                    "error": f"IBKR connection failed on {body.ibkr_host}:{new_port} ({msg_d or msg_e}). Check TWS port (7496/7497) or Gateway (4001/4002).",
                    "health": runtime.get_health_payload(),
                },
                status_code=400,
            )
        runtime.app_mode = "ibkr"
        if ok_d:
            runtime.quotes.clear()
            runtime.series_map.clear()
            plan = runtime.current_stream_plan()
            await runtime.ib_data.subscribe_watchlist(plan["active_symbols"], use_overnight=runtime.use_overnight)
            bars = await runtime.ib_data.fetch_bars(runtime.active_symbol, runtime.active_tf, runtime.use_rth, runtime.use_overnight)
            spec = resolve_instrument(runtime.active_symbol)
            runtime.series_map[f"{runtime.active_symbol}:{runtime.active_tf}"] = BarSeries(runtime.active_symbol, runtime.active_tf, spec.min_tick, bars)
    else:
        await runtime.ib_data.disconnect()
        await runtime.ib_exec.disconnect()
        runtime.app_mode = "replay"
        runtime.series_map.clear()
        runtime._seed_sim_watchlist(runtime.current_stream_plan()["active_symbols"])

    return JSONResponse({"ok": True, "mode": runtime.app_mode, "health": runtime.get_health_payload(), "state": runtime.get_state_payload()})


@app.post("/api/connection/disconnect")
async def api_disconnect() -> JSONResponse:
    await runtime.ib_data.disconnect()
    await runtime.ib_exec.disconnect()
    runtime.app_mode = "replay"
    runtime.series_map.clear()
    runtime._seed_sim_watchlist(runtime.current_stream_plan()["active_symbols"])
    return JSONResponse({"ok": True, "health": runtime.get_health_payload(), "state": runtime.get_state_payload()})


@app.post("/api/risk/config")
async def api_risk_config(body: RiskUpdateRequest) -> JSONResponse:
    for k, v in body.model_dump(exclude_none=True).items():
        if hasattr(runtime.risk_cfg, k):
            setattr(runtime.risk_cfg, k, v)
    return JSONResponse({"ok": True, "risk": runtime.risk_cfg.to_dict()})


@app.post("/api/risk/arm-live")
async def api_arm_live(body: ArmLiveRequest) -> JSONResponse:
    if body.armed and body.confirmation.strip().upper() != "LIVE":
        raise HTTPException(status_code=400, detail="Type LIVE to confirm arming live execution.")
    runtime.risk_cfg.live_armed = bool(body.armed)
    return JSONResponse({"ok": True, "live_armed": runtime.risk_cfg.live_armed})


def _resolve_das_qty(sym: str, explicit_qty: Optional[int], entry: float, stop: Optional[float]) -> int:
    if explicit_qty is not None and explicit_qty > 0:
        return int(explicit_qty)
    spec = resolve_instrument(sym)
    if runtime.risk_cfg.sizing_mode == "risk" and stop is not None and abs(entry - stop) > 0:
        max_q = runtime.risk_cfg.max_qty_for(spec)
        if not spec.is_future and entry > 0 and runtime.risk_cfg.max_notional_usd > 0:
            max_q = min(max_q, max(1, int(runtime.risk_cfg.max_notional_usd // (entry * spec.multiplier))))
        return compute_risk_qty(
            risk_dollars=runtime.risk_cfg.default_risk_dollars,
            entry=entry,
            stop=stop,
            multiplier=spec.multiplier,
            max_qty=max_q,
            min_qty=1,
        )
    return max(1, int(runtime.risk_cfg.default_fixed_qty))


@app.post("/api/order/das-entry")
async def api_das_entry(body: DasEntryRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    spec = resolve_instrument(sym)
    act = body.action.upper()
    is_buy = act == "BUY"
    q = runtime.quotes.get(sym, {})
    bid = float(q.get("bid") or 0.0)
    ask = float(q.get("ask") or 0.0)
    last = float(q.get("last") or spec.base_price)

    mode = body.entry_mode.lower()
    if mode == "mkt":
        entry_type = "MKT"
        entry_px = None
        ref = (ask if is_buy else bid) or last
    elif mode == "ask_plus":
        entry_type = "LMT"
        base = ask or last
        entry_px = quantize_price(base + float(body.offset), spec.min_tick)
        ref = entry_px
    elif mode == "bid_minus":
        entry_type = "LMT"
        base = bid or last
        entry_px = quantize_price(base - float(body.offset), spec.min_tick)
        ref = entry_px
    elif mode == "mid":
        entry_type = "LMT"
        mid = 0.5 * (bid + ask) if (bid > 0 and ask > 0) else last
        entry_px = quantize_price(mid, spec.min_tick)
        ref = entry_px
    else:
        entry_type = "LMT"
        entry_px = quantize_price(body.entry_price if body.entry_price else last, spec.min_tick)
        ref = entry_px

    eff_tif = (body.tif or runtime.risk_cfg.default_tif or "DAY").upper()
    eff_override = bool(body.override_fat_finger or runtime.risk_cfg.override_fat_finger)
    use_ib = runtime.active_exec_target() == "ibkr"

    if body.attach_bracket:
        def_tks = runtime.risk_cfg.default_stop_ticks if spec.is_future else runtime.risk_cfg.default_equity_stop_ticks
        stop_dist = def_tks * spec.min_tick
        stop_px = quantize_price(body.stop_price, spec.min_tick) if (body.stop_price and body.stop_price > 0) else quantize_price(
            ref - stop_dist if is_buy else ref + stop_dist, spec.min_tick
        )
        eff_dist = max(spec.min_tick, abs(ref - stop_px))
        tp1_px = quantize_price(body.tp1_price, spec.min_tick) if body.tp1_price is not None else quantize_price(
            ref + eff_dist if is_buy else ref - eff_dist, spec.min_tick
        )
        tp2_px = quantize_price(body.tp2_price, spec.min_tick) if body.tp2_price is not None else quantize_price(
            ref + 2.0 * eff_dist if is_buy else ref - 2.0 * eff_dist, spec.min_tick
        )
        qty = _resolve_das_qty(sym, body.qty, ref, stop_px)
        req = BracketRequest(
            symbol=sym,
            action=act,
            qty=qty,
            entry_type=entry_type,
            entry_price=entry_px,
            stop_price=stop_px,
            tp1_price=tp1_px,
            tp2_price=tp2_px,
            split_bracket=runtime.risk_cfg.split_bracket if body.split_bracket is None else body.split_bracket,
            tif=eff_tif,
            outside_rth=runtime.risk_cfg.allow_outside_rth,
            override_fat_finger=eff_override or (entry_type == "MKT"),
        )
        if use_ib:
            ok, msg, orders = await runtime.ib_exec.place_bracket(req)
        else:
            ok, msg, orders = runtime.sim_exec.place_bracket(req)
        if not ok:
            return JSONResponse({"ok": False, "error": msg}, status_code=400)
        return JSONResponse({"ok": True, "orders": [o.to_dict() for o in orders], "qty": qty})

    qty = _resolve_das_qty(sym, body.qty, ref, None)
    if use_ib:
        ok, msg, o = await runtime.ib_exec.place_order(sym, act, entry_type, qty, limit_price=entry_px, tif=eff_tif, override_fat_finger=eff_override or (entry_type == "MKT"))
    else:
        ok, msg, o = runtime.sim_exec.place_order(sym, act, entry_type, qty, limit_price=entry_px, tif=eff_tif, override_fat_finger=eff_override or (entry_type == "MKT"))
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "order": o.to_dict() if o else None, "qty": qty})


@app.post("/api/order/modify-batch")
async def api_modify_batch(body: ModifyBatchBody) -> JSONResponse:
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    use_ib = runtime.active_exec_target() == "ibkr"
    for item in body.modifications:
        sym = (item.symbol or runtime.active_symbol).upper()
        req = OrderModifyRequest(
            order_id=item.order_id,
            symbol=sym,
            new_price=item.new_price,
            new_stop_price=item.new_stop_price,
            new_qty=item.new_qty,
            override_fat_finger=item.override_fat_finger,
        )
        if use_ib:
            ok, msg, o = await runtime.ib_exec.modify_order(req)
            await asyncio.sleep(0.05)
        else:
            ok, msg, o = runtime.sim_exec.modify_order(req)
        if ok and o:
            results.append(o.to_dict())
        else:
            errors.append(f"#{item.order_id}: {msg}")
    if errors and not results:
        return JSONResponse({"ok": False, "error": "; ".join(errors)}, status_code=400)
    return JSONResponse({"ok": len(errors) == 0, "orders": results, "errors": errors})


@app.post("/api/order/cancel")
async def api_cancel(body: CancelOrderBody) -> JSONResponse:
    if runtime.active_exec_target() == "ibkr":
        ok, msg = await runtime.ib_exec.cancel_order(body.order_id)
    else:
        ok, msg = runtime.sim_exec.cancel_order(body.order_id)
    if not ok:
        return JSONResponse({"ok": False, "error": msg}, status_code=400)
    return JSONResponse({"ok": True, "message": msg})


@app.post("/api/orders/sync")
async def api_sync_orders() -> JSONResponse:
    if runtime.active_exec_target() == "ibkr":
        orders = await runtime.ib_exec.sync_open_orders(runtime.active_symbol)
        positions = runtime.ib_exec.get_all_positions()
    else:
        orders = runtime.sim_exec.get_open_orders(runtime.active_symbol)
        positions = runtime.sim_exec.get_all_positions()
    return JSONResponse({"ok": True, "orders": [o.to_dict() for o in orders], "positions": [p.to_dict() for p in positions]})


@app.post("/api/order/action")
async def api_order_action(body: ActionBody) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    spec = resolve_instrument(sym)
    act = body.action.lower()
    use_ib = runtime.active_exec_target() == "ibkr"

    if act in ("scale_25", "scale_50", "scale_75"):
        pct = {"scale_25": 0.25, "scale_50": 0.50, "scale_75": 0.75}[act]
        positions = runtime.ib_exec.get_all_positions() if use_ib else runtime.sim_exec.get_all_positions()
        pos = next((p for p in positions if p.symbol == sym), None)
        if not pos or pos.qty == 0:
            return JSONResponse({"ok": False, "error": f"No open position in {sym}."}, status_code=400)
        sq = max(1, int(round(abs(pos.qty) * pct)))
        opp = "SELL" if pos.qty > 0 else "BUY"
        rem_qty = max(0, abs(int(pos.qty)) - sq)
        if use_ib:
            ok, msg, o = await runtime.ib_exec.place_order(sym, opp, "MKT", sq, override_fat_finger=True)
            trimmed = await runtime.ib_exec.trim_exit_orders_to_qty(sym, rem_qty, opp) if ok else {"resized": 0, "cancelled": 0}
        else:
            ok, msg, o = runtime.sim_exec.place_order(sym, opp, "MKT", sq, override_fat_finger=True)
            trimmed = runtime.sim_exec.trim_exit_orders_to_qty(sym, rem_qty, opp) if ok else {"resized": 0, "cancelled": 0}
        return JSONResponse({"ok": ok, "message": msg, "qty": sq, "remaining_qty": rem_qty, "trimmed": trimmed, "order": o.to_dict() if o else None}, status_code=200 if ok else 400)

    if act == "breakeven":
        moved = await runtime.ib_exec.move_stops_to_breakeven(sym) if use_ib else runtime.sim_exec.move_stops_to_breakeven(sym)
        return JSONResponse({"ok": True, "moved": moved})

    if act == "trail_prior_bar":
        if use_ib:
            await runtime.ib_exec.sync_open_orders(sym)
        positions = runtime.ib_exec.get_all_positions() if use_ib else runtime.sim_exec.get_all_positions()
        pos = next((p for p in positions if p.symbol == sym), None)
        if not pos or pos.qty == 0:
            return JSONResponse({"ok": False, "error": f"No open position in {sym} to trail."}, status_code=400)
        ser = runtime._ensure_series(sym, runtime.active_tf)
        pb = ser.prior_completed_bar()
        if not pb:
            return JSONResponse({"ok": False, "error": "No prior completed bar available."}, status_code=400)
        target_stop = quantize_price(float(pb["low"] if pos.qty > 0 else pb["high"]), spec.min_tick)
        # Guard against moving protective stop across current market (immediate trigger)
        q = runtime.quotes.get(sym, {})
        ref_px = float(q.get("bid" if pos.qty > 0 else "ask") or q.get("last") or 0.0)
        if ref_px > 0:
            if pos.qty > 0 and target_stop >= ref_px:
                return JSONResponse(
                    {"ok": False, "error": f"Prior {runtime.active_tf} bar low {target_stop} is at/above current price {ref_px} — moving stop there would trigger immediately."},
                    status_code=400,
                )
            if pos.qty < 0 and target_stop <= ref_px:
                return JSONResponse(
                    {"ok": False, "error": f"Prior {runtime.active_tf} bar high {target_stop} is at/below current price {ref_px} — moving stop there would trigger immediately."},
                    status_code=400,
                )
        exit_action = "SELL" if pos.qty > 0 else "BUY"
        open_orders = runtime.ib_exec.get_open_orders(sym) if use_ib else runtime.sim_exec.get_open_orders(sym)
        stops = [o for o in open_orders if o.order_type in ("STP", "STP LMT") and o.action.upper() == exit_action]
        if not stops:
            return JSONResponse({"ok": False, "error": f"No protective exit stop orders for {sym}."}, status_code=400)
        moved_orders = []
        for s in stops:
            req = OrderModifyRequest(order_id=s.order_id, symbol=sym, new_stop_price=target_stop)
            if use_ib:
                ok, _, mo = await runtime.ib_exec.modify_order(req)
            else:
                ok, _, mo = runtime.sim_exec.modify_order(req)
            if ok and mo:
                moved_orders.append(mo.to_dict())
        return JSONResponse({"ok": True, "tf": runtime.active_tf, "stop_price": target_stop, "orders": moved_orders})

    if act == "cancel_all":
        cnt = await runtime.ib_exec.cancel_all(sym) if use_ib else runtime.sim_exec.cancel_all(sym)
        return JSONResponse({"ok": True, "cancelled": cnt})

    if act == "flatten":
        res = await runtime.ib_exec.flatten_and_cancel_all(sym) if use_ib else runtime.sim_exec.flatten_and_cancel_all(sym)
        return JSONResponse({"ok": True, **res})

    raise HTTPException(status_code=400, detail=f"Unknown action: {act}")


@app.get("/api/alerts")
async def api_alerts() -> JSONResponse:
    return JSONResponse({"rules": runtime.alerts.list_rules(), "events": runtime.alerts.list_events()})


@app.post("/api/alerts/rule")
async def api_alerts_rule(body: AlertRuleRequest) -> JSONResponse:
    try:
        rule = runtime.alerts.add_rule(body.model_dump())
        streamed_added = False
        if body.auto_stream and rule.scope.startswith("list:"):
            wl_name = rule.scope[5:]
            if runtime.store.ensure_watchlist_streamed(wl_name):
                streamed_added = True
                runtime.schedule_stream_sync()
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse({
        "ok": True,
        "rule": rule.to_dict(),
        "rules": runtime.alerts.list_rules(),
        "stream_added": streamed_added,
        "stream_plan": runtime.current_stream_plan(),
    })


@app.post("/api/alerts/rule/toggle")
async def api_alerts_toggle(body: AlertToggleRequest) -> JSONResponse:
    rule = runtime.alerts.toggle_rule(body.id, body.enabled)
    if not rule:
        return JSONResponse({"ok": False, "error": f"Rule '{body.id}' not found"}, status_code=404)
    return JSONResponse({"ok": True, "rule": rule.to_dict(), "rules": runtime.alerts.list_rules()})


@app.post("/api/alerts/rule/delete")
async def api_alerts_delete(body: AlertDeleteRequest) -> JSONResponse:
    ok = runtime.alerts.delete_rule(body.id)
    return JSONResponse({"ok": ok, "rules": runtime.alerts.list_rules()})


@app.post("/api/alerts/clear")
async def api_alerts_clear() -> JSONResponse:
    runtime.alerts.clear_events()
    return JSONResponse({"ok": True, "events": []})


@app.post("/api/alerts/test")
async def api_alerts_test(body: AlertTestRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    q = runtime.quotes.get(sym, {})
    px = float(q.get("last") or q.get("bid") or q.get("ask") or resolve_instrument(sym).base_price)
    ev = runtime.alerts.trigger_test_alert(sym, px)
    runtime._enqueue_immediate({"type": "alert_triggered", "alert": ev})
    return JSONResponse({"ok": True, "alert": ev, "events": runtime.alerts.list_events()})


@app.get("/api/indicators/config")
async def api_indicators_get() -> JSONResponse:
    return JSONResponse({
        "ok": True,
        "config": runtime.indicators.get_config(),
        "avwaps": runtime.indicators.get_avwaps(runtime.active_symbol),
    })


@app.post("/api/indicators/config")
async def api_indicators_set(body: IndicatorConfigRequest) -> JSONResponse:
    cfg = runtime.indicators.update_config(
        ma_configs=body.ma_configs,
        show_vwap=body.show_vwap,
        show_levels=body.show_levels,
        show_owl_volume=body.show_owl_volume,
        show_bid_ask=body.show_bid_ask,
    )
    return JSONResponse({
        "ok": True,
        "config": cfg,
        "chart": runtime.get_bars_payload(runtime.active_symbol, runtime.active_tf),
    })


@app.post("/api/indicators/avwap/add")
async def api_avwap_add(body: AvwapAddRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    try:
        item = runtime.indicators.add_avwap(sym, body.anchor_ts, label=body.label, color=body.color)
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    return JSONResponse({
        "ok": True,
        "avwap": item,
        "chart": runtime.get_bars_payload(sym, runtime.active_tf),
    })


@app.post("/api/indicators/avwap/remove")
async def api_avwap_remove(body: AvwapRemoveRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    ok = runtime.indicators.remove_avwap(sym, body.id)
    return JSONResponse({
        "ok": ok,
        "chart": runtime.get_bars_payload(sym, runtime.active_tf),
    })


@app.post("/api/indicators/avwap/clear")
async def api_avwap_clear(body: AvwapClearRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    runtime.indicators.clear_avwaps(sym)
    return JSONResponse({
        "ok": True,
        "chart": runtime.get_bars_payload(sym, runtime.active_tf),
    })


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    await ws.accept()
    runtime.ws_clients.add(ws)
    try:
        await ws.send_text(json.dumps({"type": "init_state", "state": runtime.get_state_payload()}))
        while True:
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
    parser = argparse.ArgumentParser(description="Live Watchlist, Multi-TF Charts & DAS Execution Studio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8799)))
    args = parser.parse_args()
    os.environ["PORT"] = str(args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
