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
from live_charts.alerts_engine import ALERT_TIMEFRAMES, AlertsEngine, PINE_GROUP_BY_CONDITION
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
from live_charts.focus_plan_store import build_focus_prep_board, save_focus_note
from live_charts.ib_watchlist_client import (
    DEFAULT_L1_LINES,
    IBWatchlistClient,
    MAX_IBKR_L1_LINES,
    resolve_equity_exchange,
)
from live_charts.indicator_store import IndicatorStore
from live_charts.morales_context import compute_morales_setup_context
from live_charts.pine_indicators import (
    compute_enabled_pine_indicators,
    evaluate_pine_alert_signals,
)
from live_charts.rvol_engine import TimeMatchedRvolEngine
from live_charts.watchlist_store import WatchlistStore

logger = logging.getLogger("serve_live_charts")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

STATIC_DIR = Path(__file__).resolve().parent / "live_charts" / "static"


# --- Request Models ---
class ConnectRequest(BaseModel):
    mode: str = "ibkr"  # replay | ibkr
    ibkr_target: str = "tws_live"  # tws_paper | gateway_paper | tws_live | gateway_live | custom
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
    tf: Optional[str] = None


class IndicatorConfigRequest(BaseModel):
    symbol: Optional[str] = None
    ma_configs: Optional[List[Dict[str, Any]]] = None
    show_vwap: Optional[bool] = None
    show_levels: Optional[bool] = None
    show_owl_volume: Optional[bool] = None
    show_bid_ask: Optional[bool] = None
    hide_past_labels: Optional[bool] = None
    pine_indicators: Optional[Dict[str, bool]] = None
    apply_as_default: bool = False


class IndicatorResetRequest(BaseModel):
    symbol: Optional[str] = None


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
    adaptive_mode: Optional[str] = None
    account_equity_usd: Optional[float] = None
    max_pos_pct: Optional[float] = None
    max_pos_cap_enabled: Optional[bool] = None


class FocusNoteRequest(BaseModel):
    symbol: str
    long_trigger: Optional[str] = None
    short_flip: Optional[str] = None
    inverse_proxy: Optional[str] = None
    notes: Optional[str] = None
    pinned: Optional[bool] = None


class StopoutActionRequest(BaseModel):
    action: str = "inc"  # inc | reset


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
    stop_mode: Optional[str] = None  # atr | pct | usd
    stop_value: Optional[float] = None
    tp1_price: Optional[float] = None
    tp2_price: Optional[float] = None
    qty: Optional[int] = None
    attach_bracket: bool = True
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


class ActionBody(BaseModel):
    symbol: Optional[str] = None
    action: str  # scale_25 | scale_50 | scale_75 | scale_pct | breakeven | trail_prior_bar | cancel_all | flatten
    pct: Optional[float] = None
    buffer: float = 0.0
    buffer_unit: str = "tks"  # tks | $


class AutoTrailRequest(BaseModel):
    symbol: Optional[str] = None
    enabled: bool = True
    tf: Optional[str] = None
    buffer: float = 0.0
    buffer_unit: str = "tks"  # tks | $


def _compute_bars_atr14(bars: List[Dict[str, Any]], length: int = 14) -> Optional[float]:
    """Compute Wilder ATR(length) for the given bar series (mean-TR fallback if sparse)."""
    if not bars or len(bars) < 2:
        return None
    trs: List[float] = []
    for i in range(1, len(bars)):
        try:
            hi = float(bars[i]["high"])
            lo = float(bars[i]["low"])
            pc = float(bars[i - 1]["close"])
        except (KeyError, TypeError, ValueError):
            continue
        trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
    if not trs:
        return None
    if len(trs) < length:
        avg = sum(trs) / len(trs)
        return round(avg, 6) if avg > 0 else None
    atr = sum(trs[:length]) / length
    for tr in trs[length:]:
        atr = (atr * (length - 1) + tr) / length
    return round(atr, 6) if atr > 0 else None


class LiveChartsRuntime:
    """Owns watchlists, multi-TF bar cache, live quotes, IBKR/Sim execution, and WS fan-out."""

    def __init__(self) -> None:
        self.ibkr_cfg = IBKRConfig(target="tws_live", port=7496, exec_client_id=321, data_client_id=322)
        self.auto_connect_ibkr: bool = os.environ.get("LIVE_CHARTS_AUTO_CONNECT", "").strip().lower() in ("1", "true", "yes")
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
        self._bars_fetched_at: Dict[str, float] = {}
        self.levels_map: Dict[str, Dict[str, float]] = {}
        # In-memory ONLY — never persisted to disk so restarting never silently resumes live trailing
        self.auto_trails: Dict[str, Dict[str, Any]] = {}
        # Session Stop-Out Canary (Martin Luk Apr 28 -9R protection)
        self.session_stopouts: int = 0
        self._counted_stopout_ids: Set[int] = set()
        self._last_pos_qty: Dict[str, Tuple[int, float]] = {}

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
        self._bar_fetch_tasks: Dict[str, asyncio.Task] = {}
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

    def ensure_bar_fetch_task(
        self, sym: str, norm_tf: str, use_rth: bool, use_overnight: bool
    ) -> asyncio.Task:
        """Return an in-flight deduplicated IBKR bar fetch task or spawn a shielded one.

        Unlike wrapping fetch_bars directly in asyncio.wait_for, callers shield this task so
        HTTP timeouts never cancel the underlying IBKR HMDS request; once completed, it updates
        series_map and pushes a `chart_refresh` event over WebSocket if still active.
        """
        cache_key = f"{sym}:{norm_tf}:{int(use_rth)}"
        existing = self._bar_fetch_tasks.get(cache_key)
        if existing is not None and not existing.done():
            return existing

        async def _do_fetch() -> None:
            try:
                bars = await self.ib_data.fetch_bars(sym, norm_tf, use_rth, use_overnight)
                if bars:
                    spec = resolve_instrument(sym)
                    self.series_map[f"{sym}:{norm_tf}"] = BarSeries(sym, norm_tf, spec.min_tick, bars)
                    self._bars_fetched_at[cache_key] = time.monotonic()
                    if sym == self.active_symbol and norm_tf == self.active_tf:
                        self._enqueue_immediate({
                            "type": "chart_refresh",
                            "chart": self.get_bars_payload(sym, norm_tf),
                        })
            except Exception as exc:
                logger.warning("background fetch_bars failed for %s %s: %s", sym, norm_tf, exc)
            finally:
                if self._bar_fetch_tasks.get(cache_key) is task:
                    self._bar_fetch_tasks.pop(cache_key, None)

        task = asyncio.create_task(_do_fetch())
        self._bar_fetch_tasks[cache_key] = task
        return task

    def _enqueue_immediate(self, payload: Dict[str, Any]) -> None:
        try:
            self._immediate_queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    def _on_order_event(self, order: OrderState) -> None:
        try:
            st = str(order.status or "").upper()
            ot = str(order.order_type or "").upper()
            oid = int(order.order_id or 0)
            if st == "FILLED" and "STP" in ot and oid > 0 and oid not in self._counted_stopout_ids:
                sym = str(order.symbol or "").upper()
                prev = self._last_pos_qty.get(sym)
                act = str(order.action or "").upper()
                fill_px = float(order.avg_fill_price or order.stop_price or 0.0)
                is_closing_loss = False
                if prev is not None:
                    pq, p_avg = prev
                    if pq > 0 and act == "SELL":
                        is_closing_loss = fill_px <= p_avg if (p_avg > 0 and fill_px > 0) else True
                    elif pq < 0 and act == "BUY":
                        is_closing_loss = fill_px >= p_avg if (p_avg > 0 and fill_px > 0) else True
                if is_closing_loss:
                    self._counted_stopout_ids.add(oid)
                    self.session_stopouts += 1
                    self._enqueue_immediate({
                        "type": "session_stopouts",
                        "session_stopouts": self.session_stopouts,
                        "symbol": sym,
                    })
        except Exception:
            pass
        self._enqueue_immediate(order.to_dict())

    def _on_position_event(self, pos: PositionState) -> None:
        try:
            sym = str(pos.symbol or "").upper()
            if sym and int(pos.qty or 0) != 0:
                self._last_pos_qty[sym] = (int(pos.qty), float(pos.avg_cost or 0.0))
        except Exception:
            pass
        self._enqueue_immediate(pos.to_dict())

    def _on_diagnostic(self, diag: Dict[str, Any]) -> None:
        self._enqueue_immediate({"type": "diagnostic", **diag})

    def _on_exec_error(self, diag: Dict[str, Any]) -> None:
        self._enqueue_immediate({"type": "diagnostic", **diag, "message": f"EXEC: {diag.get('message', '')}"})

    def _needed_pine_groups_by_tf(self) -> Dict[str, Set[str]]:
        by_tf: Dict[str, Set[str]] = {}
        for r in self.alerts.rules:
            if r.enabled and r.condition in PINE_GROUP_BY_CONDITION:
                eff_tf = r.tf if r.tf in ALERT_TIMEFRAMES else "1D"
                by_tf.setdefault(eff_tf, set()).add(PINE_GROUP_BY_CONDITION[r.condition])
        return by_tf

    def _series_lookup(self, sym: str, tf: str) -> Optional[List[Dict[str, Any]]]:
        ser = self.series_map.get(f"{sym}:{tf}")
        if ser and ser.bars:
            return ser.bars
        return None

    def _eval_pine_signals_by_tf(self, sym: str, q: Dict[str, Any]) -> Optional[Dict[str, Dict[str, Any]]]:
        by_tf = self._needed_pine_groups_by_tf()
        if not by_tf:
            return None
        spec = resolve_instrument(sym)
        out: Dict[str, Dict[str, Any]] = {}
        for eff_tf, groups in by_tf.items():
            bars = self._series_lookup(sym, eff_tf)
            out[eff_tf] = evaluate_pine_alert_signals(
                symbol=sym,
                quote=q,
                bars=bars,
                tf=eff_tf,
                is_future=spec.is_future,
                min_tick=spec.min_tick,
                series_lookup=self._series_lookup,
                needed_groups=groups,
            )
        return out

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
            pine_by_tf = self._eval_pine_signals_by_tf(sym, q)
            for ev in self.alerts.evaluate_quote(
                q,
                active_watchlist_syms=active_syms,
                watchlist_map=wl_map,
                live_vwap=live_vwap,
                live_avwaps=live_avwaps,
                series_lookup=self._series_lookup,
                pine_signals_by_tf=pine_by_tf,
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
            at_cfg = self.auto_trails.get(sym)
            if at_cfg and at_cfg.get("enabled") and at_cfg.get("tf") != self.active_tf and (last > 0 or vol_delta > 0):
                self._ensure_series(sym, at_cfg["tf"]).update_live_tick(last if last > 0 else ref, vol_delta)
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
        morales_ctx = compute_morales_setup_context(
            sym,
            intraday_bars=bars,
            tf=norm_tf,
            quote=self.quotes.get(sym),
            qqq_quote=self.quotes.get("QQQ"),
            is_future=spec.is_future,
        )
        if norm_tf not in ("1D", "1W") and not spec.is_future:
            for mk, mv in (morales_ctx.get("daily_levels") or {}).items():
                if mk not in merged_lvls and mv is not None:
                    merged_lvls[mk] = mv
        ind_cfg = self.indicators.get_config(sym)
        sym_avwaps = self.indicators.get_avwaps(sym)
        pine_flags = ind_cfg.get("pine_indicators") or {}
        pine_payload = compute_enabled_pine_indicators(
            symbol=sym,
            bars=bars,
            tf=norm_tf,
            min_tick=spec.min_tick,
            is_future=spec.is_future,
            pine_flags=pine_flags,
            quote=self.quotes.get(sym),
            series_lookup=self._series_lookup,
            hide_past_labels=bool(ind_cfg.get("hide_past_labels", True)),
        )
        return {
            "symbol": sym,
            "tf": norm_tf,
            "tf_atr14": _compute_bars_atr14(bars),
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
            "pine": pine_payload,
            "morales": morales_ctx,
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
            "auto_trails": dict(self.auto_trails),
            "session_stopouts": self.session_stopouts,
            "alerts": {"rules": self.alerts.list_rules(), "events": self.alerts.list_events()},
            "indicators": self.indicators.get_config(self.active_symbol),
            "health": self.get_health_payload(),
            "port_presets": IBKR_PORT_PRESETS,
        }

    def compute_trail_target(self, sym: str, tf: str, pos_qty: int, buffer: float = 0.0, buffer_unit: str = "tks") -> Tuple[Optional[float], Optional[Dict[str, Any]]]:
        spec = resolve_instrument(sym)
        ser = self._ensure_series(sym, tf)
        pb = ser.prior_completed_bar()
        if not pb:
            return None, None
        raw_buf = max(0.0, float(buffer or 0.0))
        buf_px = raw_buf if str(buffer_unit).lower() in ("$", "pts") else raw_buf * spec.min_tick
        if pos_qty > 0:
            target = quantize_price(float(pb["low"]) - buf_px, spec.min_tick)
        else:
            target = quantize_price(float(pb["high"]) + buf_px, spec.min_tick)
        return target, pb

    async def execute_trail_prior_bar(
        self,
        sym: str,
        tf: str,
        buffer: float = 0.0,
        buffer_unit: str = "tks",
        ratchet_only: bool = False,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        sym = sym.upper()
        norm_tf = normalize_tf(tf)
        use_ib = self.active_exec_target() == "ibkr"
        if use_ib:
            await self.ib_exec.sync_open_orders(sym)
        positions = self.ib_exec.get_all_positions() if use_ib else self.sim_exec.get_all_positions()
        pos = next((p for p in positions if p.symbol == sym), None)
        if not pos or pos.qty == 0:
            return False, f"No open position in {sym} to trail.", {"disarm": True}

        target_stop, pb = self.compute_trail_target(sym, norm_tf, int(pos.qty), buffer=buffer, buffer_unit=buffer_unit)
        if target_stop is None or pb is None:
            return False, "No prior completed bar available.", {}

        q = self.quotes.get(sym, {})
        ref_px = float(q.get("bid" if pos.qty > 0 else "ask") or q.get("last") or 0.0)
        if ref_px > 0:
            if pos.qty > 0 and target_stop >= ref_px:
                return False, f"Prior {norm_tf} bar low {target_stop} is at/above current price {ref_px} — moving stop there would trigger immediately.", {}
            if pos.qty < 0 and target_stop <= ref_px:
                return False, f"Prior {norm_tf} bar high {target_stop} is at/below current price {ref_px} — moving stop there would trigger immediately.", {}

        exit_action = "SELL" if pos.qty > 0 else "BUY"
        open_orders = self.ib_exec.get_open_orders(sym) if use_ib else self.sim_exec.get_open_orders(sym)
        stops = [o for o in open_orders if o.order_type in ("STP", "STP LMT") and o.action.upper() == exit_action]
        if not stops:
            return False, f"No protective exit stop orders for {sym}.", {"disarm": True}

        moved_orders: List[Dict[str, Any]] = []
        skipped_ratchet = 0
        for s in stops:
            cur_stp = s.stop_price
            if ratchet_only and cur_stp is not None:
                if pos.qty > 0 and target_stop <= float(cur_stp):
                    skipped_ratchet += 1
                    continue
                if pos.qty < 0 and target_stop >= float(cur_stp):
                    skipped_ratchet += 1
                    continue
            req = OrderModifyRequest(order_id=s.order_id, symbol=sym, new_stop_price=target_stop)
            if use_ib:
                ok, _, mo = await self.ib_exec.modify_order(req)
            else:
                ok, _, mo = self.sim_exec.modify_order(req)
            if ok and mo:
                moved_orders.append(mo.to_dict())
        return True, "ok", {
            "tf": norm_tf,
            "stop_price": target_stop,
            "buffer": float(buffer or 0.0),
            "buffer_unit": str(buffer_unit),
            "orders": moved_orders,
            "skipped_ratchet": skipped_ratchet,
        }

    def _emit_auto_trail_state(self, message: str = "", severity: str = "ok") -> None:
        self._enqueue_immediate({
            "type": "auto_trail_state",
            "auto_trails": dict(self.auto_trails),
            "message": message,
            "severity": severity,
        })

    async def start_background_tasks(self) -> None:
        self._tasks = [
            asyncio.create_task(self._sim_tick_loop()),
            asyncio.create_task(self._broadcast_loop()),
            asyncio.create_task(self._tws_sync_loop()),
            asyncio.create_task(self._auto_trail_loop()),
        ]

    async def _auto_trail_loop(self) -> None:
        """Evaluates armed Auto-Trail symbols every 0.5s; ratchets stops ONLY on new candle close."""
        while True:
            try:
                for sym, cfg in list(self.auto_trails.items()):
                    if not cfg.get("enabled"):
                        continue
                    tf = cfg.get("tf") or self.active_tf
                    ser = self._ensure_series(sym, tf)
                    pb = ser.prior_completed_bar()
                    if not pb:
                        continue
                    pb_ts = int(pb["time"])
                    if pb_ts <= int(cfg.get("last_completed_ts", 0)):
                        continue
                    cfg["last_completed_ts"] = pb_ts
                    ok, msg, res = await self.execute_trail_prior_bar(
                        sym,
                        tf,
                        buffer=float(cfg.get("buffer", 0.0)),
                        buffer_unit=str(cfg.get("buffer_unit", "tks")),
                        ratchet_only=True,
                    )
                    if res.get("disarm"):
                        self.auto_trails.pop(sym, None)
                        self._emit_auto_trail_state(f"Auto-Trail stopped on {sym}: {msg}", severity="warn")
                    elif ok and res.get("orders"):
                        cfg["last_moved_price"] = res["stop_price"]
                        cfg["last_status"] = f"Moved → {res['stop_price']}"
                        self._emit_auto_trail_state(
                            f"Auto-Trail ({tf}) {sym}: moved {len(res['orders'])} stop(s) → {res['stop_price']}",
                            severity="ok",
                        )
                    elif ok and res.get("skipped_ratchet"):
                        cfg["last_status"] = f"Held (ratchet kept tighter stop)"
                await asyncio.sleep(0.5)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("auto_trail_loop warning: %s", exc)
                await asyncio.sleep(1.0)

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
                    if not self.ws_clients:
                        await asyncio.sleep(0.5)
                        continue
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
                            # Skip synthetic alerts during startup window while TWS Live auto-connects
                            in_startup = self.auto_connect_ibkr and (time.time() - self.started_ts) < 12.0
                            if not in_startup:
                                pine_by_tf = self._eval_pine_signals_by_tf(sym, q)
                                for ev in self.alerts.evaluate_quote(
                                    q,
                                    active_watchlist_syms=active_syms,
                                    watchlist_map=wl_map,
                                    series_lookup=self._series_lookup,
                                    pine_signals_by_tf=pine_by_tf,
                                ):
                                    self._enqueue_immediate({"type": "alert_triggered", "alert": ev})
                        except Exception:
                            pass
                        self.sim_exec.update_market(sym, new_last, bid, ask)
                        if sym == self.active_symbol:
                            ser = self._ensure_series(sym, self.active_tf)
                            ser.update_live_tick(new_last, vol_inc)
                            self._dirty_bar = True
                        at_cfg = self.auto_trails.get(sym)
                        if at_cfg and at_cfg.get("enabled") and at_cfg.get("tf") != self.active_tf:
                            self._ensure_series(sym, at_cfg["tf"]).update_live_tick(new_last, vol_inc)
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
        last_eq_venue: Optional[str] = None
        while True:
            try:
                # Auto-switch equity L1 routing across Blue Ocean ATS <-> SMART transitions (03:50 / 20:00 ET)
                if self.app_mode == "ibkr" and self.ib_data.connected:
                    want_venue = resolve_equity_exchange(self.use_overnight)
                    if last_eq_venue is not None and want_venue != last_eq_venue:
                        logger.info("Equity session transition %s -> %s; re-syncing streams", last_eq_venue, want_venue)
                        self.schedule_stream_sync()
                    last_eq_venue = want_venue
                else:
                    last_eq_venue = None

                if self.ib_exec.connected:
                    orders = await self.ib_exec.sync_open_orders(self.active_symbol)
                    positions = self.ib_exec.get_all_positions()
                    sig = (
                        self.active_symbol,
                        tuple((o.order_id, o.client_id, o.status, o.limit_price, o.stop_price, o.qty) for o in sorted(orders, key=lambda x: (x.client_id, x.order_id))),
                        tuple((p.symbol, p.qty, round(p.avg_cost, 4), round(p.unrealized_pnl, 2)) for p in sorted(positions, key=lambda x: x.symbol)),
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
                await asyncio.sleep(4.0)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("tws_sync_loop warning: %s", exc)
                await asyncio.sleep(4.0)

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
                await asyncio.sleep(0.08 if (self.ws_clients or not self._immediate_queue.empty()) else 0.25)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("broadcast_loop warning: %s", exc)
                await asyncio.sleep(0.1)


runtime = LiveChartsRuntime()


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
            runtime.quotes.clear()
            runtime.series_map.clear()
            runtime.alerts.clear_events()
            runtime.alerts._prev_price.clear()
            runtime.alerts._prev_vwap.clear()
            plan = runtime.current_stream_plan()
            await runtime.ib_data.subscribe_watchlist(plan["active_symbols"], use_overnight=runtime.use_overnight)
            bars = await runtime.ib_data.fetch_bars(runtime.active_symbol, runtime.active_tf, runtime.use_rth, runtime.use_overnight)
            spec = resolve_instrument(runtime.active_symbol)
            runtime.series_map[f"{runtime.active_symbol}:{runtime.active_tf}"] = BarSeries(runtime.active_symbol, runtime.active_tf, spec.min_tick, bars)
        runtime._enqueue_immediate({"type": "health_update", "health": runtime.get_health_payload()})
        await runtime._broadcast_json({"type": "init_state", "state": runtime.get_state_payload()})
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
        cache_key = f"{sym}:{norm_tf}:{int(runtime.use_rth)}"
        series_key = f"{sym}:{norm_tf}"
        spec = resolve_instrument(sym)
        ser_existing = runtime.series_map.get(series_key)
        existing_bars = ser_existing.bars if ser_existing is not None else []
        if len(existing_bars) < 5:
            cached = load_bars_parquet(sym, norm_tf)
            if cached:
                runtime.series_map[series_key] = BarSeries(sym, norm_tf, spec.min_tick, cached)
                existing_bars = cached
            elif ser_existing is None:
                runtime.series_map[series_key] = BarSeries(sym, norm_tf, spec.min_tick, [])
        has_bars = len(existing_bars) >= 5
        is_fresh = (
            has_bars
            and (time.monotonic() - runtime._bars_fetched_at.get(cache_key, 0.0)) < 20.0
        )
        if not is_fresh:
            task = runtime.ensure_bar_fetch_task(sym, norm_tf, runtime.use_rth, runtime.use_overnight)
            wait_s = 15.0 if not has_bars else 0.8
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=wait_s)
            except asyncio.TimeoutError:
                logger.info(
                    "fetch_bars still running for %s %s after %.1fs (has_bars=%s) — will push chart_refresh via WS",
                    sym, norm_tf, wait_s, has_bars,
                )
        if sym not in runtime.ib_data.subscribed_symbols():
            runtime.schedule_stream_sync()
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
            runtime.alerts.clear_events()
            runtime.alerts._prev_price.clear()
            runtime.alerts._prev_vwap.clear()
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
    runtime.auto_trails.clear()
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


def _resolve_das_qty_detail(sym: str, explicit_qty: Optional[int], entry: float, stop: Optional[float]) -> Tuple[int, Optional[str]]:
    if explicit_qty is not None and explicit_qty > 0:
        return int(explicit_qty), None
    spec = resolve_instrument(sym)
    if runtime.risk_cfg.sizing_mode == "risk" and stop is not None and abs(entry - stop) > 0:
        max_q = runtime.risk_cfg.max_qty_for(spec)
        cap_reason: Optional[str] = None
        if not spec.is_future and entry > 0 and runtime.risk_cfg.max_notional_usd > 0:
            n_cap = max(1, int(runtime.risk_cfg.max_notional_usd // (entry * spec.multiplier)))
            if n_cap < max_q:
                max_q = n_cap
                cap_reason = "max notional"
        # Martin Luk 2026 Max Position % of Equity Cap (survives overnight gaps on ultra-tight stops)
        if (
            not spec.is_future
            and entry > 0
            and getattr(runtime.risk_cfg, "max_pos_cap_enabled", True)
            and float(getattr(runtime.risk_cfg, "account_equity_usd", 0.0) or 0.0) > 0
            and float(getattr(runtime.risk_cfg, "max_pos_pct", 0.0) or 0.0) > 0
        ):
            eq_usd = float(runtime.risk_cfg.account_equity_usd)
            pct = float(runtime.risk_cfg.max_pos_pct)
            pct_cap = max(1, int((eq_usd * (pct / 100.0)) // (entry * spec.multiplier)))
            if pct_cap < max_q:
                max_q = pct_cap
                cap_reason = f"{pct:g}% eq cap"
        raw_q = compute_risk_qty(
            risk_dollars=runtime.risk_cfg.default_risk_dollars,
            entry=entry,
            stop=stop,
            multiplier=spec.multiplier,
            max_qty=10**9,
            min_qty=0,
        )
        if raw_q > max_q:
            return max_q, (cap_reason or "max qty cap")
        return raw_q, None
    return max(1, int(runtime.risk_cfg.default_fixed_qty)), None


def _resolve_das_qty(sym: str, explicit_qty: Optional[int], entry: float, stop: Optional[float]) -> int:
    q, _ = _resolve_das_qty_detail(sym, explicit_qty, entry, stop)
    return q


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
    elif mode == "stp":
        entry_type = "STP"
        entry_px = quantize_price(body.entry_price if body.entry_price else last, spec.min_tick)
        ref = entry_px
    elif mode == "stp_lmt":
        entry_type = "STP LMT"
        entry_px = quantize_price(body.entry_price if body.entry_price else last, spec.min_tick)
        ref = entry_px
    else:
        entry_type = "LMT"
        entry_px = quantize_price(body.entry_price if body.entry_price else last, spec.min_tick)
        ref = entry_px

    eff_tif = (body.tif or runtime.risk_cfg.default_tif or "DAY").upper()
    raw_adp = str(body.adaptive or runtime.risk_cfg.adaptive_mode or "Off").strip()
    eff_adaptive = raw_adp if raw_adp in ("Off", "Normal", "Urgent", "Patient") else "Off"
    eff_override = bool(body.override_fat_finger or runtime.risk_cfg.override_fat_finger)
    use_ib = runtime.active_exec_target() == "ibkr"

    if body.attach_bracket:
        if body.stop_price and body.stop_price > 0:
            stop_px = quantize_price(body.stop_price, spec.min_tick)
        else:
            s_mode = (body.stop_mode or "").strip().lower()
            s_val = float(body.stop_value) if (body.stop_value is not None and body.stop_value > 0) else None
            if s_mode == "atr":
                mult = s_val if s_val is not None else 1.0
                ser = runtime._ensure_series(sym, runtime.active_tf)
                atr_val = _compute_bars_atr14(ser.bars)
                stop_dist = (atr_val * mult) if (atr_val and atr_val > 0) else (ref * 0.01 * mult)
            elif s_mode == "uc_low":
                buf_pct = s_val if s_val is not None else 0.2
                ser = runtime._ensure_series(sym, runtime.active_tf)
                blvls = compute_bar_levels(ser.bars, is_future=spec.is_future)
                if is_buy:
                    ql = float(q.get("low") or 0.0)
                    bl = float(blvls.get("LOD") or 0.0)
                    cands = [x for x in (ql, bl) if x > 0]
                    sess_lo = min(cands) if cands else (ref * 0.985)
                    raw_stop = sess_lo * (1.0 - buf_pct / 100.0)
                    stop_dist = ref - raw_stop
                else:
                    qh = float(q.get("high") or 0.0)
                    bh = float(blvls.get("HOD") or 0.0)
                    cands = [x for x in (qh, bh) if x > 0]
                    sess_hi = max(cands) if cands else (ref * 1.015)
                    raw_stop = sess_hi * (1.0 + buf_pct / 100.0)
                    stop_dist = raw_stop - ref
                # Morales empirical 1.0% floor and 5.0% OWL max cap
                stop_dist = max(ref * 0.01, min(ref * 0.05, stop_dist))
            elif s_mode == "pct":
                pct = s_val if s_val is not None else 1.5
                stop_dist = ref * (pct / 100.0)
            elif s_mode == "usd":
                stop_dist = s_val if s_val is not None else (spec.min_tick * 12 if spec.is_future else 1.0)
            else:
                def_tks = runtime.risk_cfg.default_stop_ticks if spec.is_future else runtime.risk_cfg.default_equity_stop_ticks
                stop_dist = def_tks * spec.min_tick
            stop_dist = max(spec.min_tick, stop_dist)
            stop_px = quantize_price(ref - stop_dist if is_buy else ref + stop_dist, spec.min_tick)
            if is_buy and stop_px >= ref:
                stop_px = quantize_price(ref - spec.min_tick, spec.min_tick)
            elif not is_buy and stop_px <= ref:
                stop_px = quantize_price(ref + spec.min_tick, spec.min_tick)
        eff_dist = max(spec.min_tick, abs(ref - stop_px))
        tp1_px = quantize_price(body.tp1_price, spec.min_tick) if body.tp1_price is not None else quantize_price(
            ref + eff_dist if is_buy else ref - eff_dist, spec.min_tick
        )
        tp2_px = quantize_price(body.tp2_price, spec.min_tick) if body.tp2_price is not None else quantize_price(
            ref + 2.0 * eff_dist if is_buy else ref - 2.0 * eff_dist, spec.min_tick
        )
        qty = _resolve_das_qty(sym, body.qty, ref, stop_px)
        if qty < 1:
            unit_risk = eff_dist * spec.multiplier
            return JSONResponse(
                {
                    "ok": False,
                    "error": (
                        f"Risk budget ${runtime.risk_cfg.default_risk_dollars:.2f} is smaller than 1-unit stop risk "
                        f"(${unit_risk:.2f}/u for {sym}). Tighten SL, raise $ Risk, switch to a smaller contract, or use Fixed Qty."
                    ),
                },
                status_code=400,
            )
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
            adaptive=eff_adaptive,
            override_fat_finger=eff_override or (entry_type == "MKT"),
        )
        if use_ib:
            ok, msg, orders = await runtime.ib_exec.place_bracket(req)
        else:
            ok, msg, orders = runtime.sim_exec.place_bracket(req)
        if not ok:
            return JSONResponse({"ok": False, "error": msg}, status_code=400)
        return JSONResponse({
            "ok": True,
            "orders": [o.to_dict() for o in orders],
            "qty": qty,
            "stop_price": stop_px,
            "stop_dist": round(eff_dist, 6),
        })

    qty = _resolve_das_qty(sym, body.qty, ref, None)
    lmt_px = entry_px if entry_type in ("LMT", "STP LMT") else None
    stp_px = entry_px if entry_type in ("STP", "STP LMT") else None
    if use_ib:
        ok, msg, o = await runtime.ib_exec.place_order(sym, act, entry_type, qty, limit_price=lmt_px, stop_price=stp_px, tif=eff_tif, adaptive=eff_adaptive, override_fat_finger=eff_override or (entry_type == "MKT"))
    else:
        ok, msg, o = runtime.sim_exec.place_order(sym, act, entry_type, qty, limit_price=lmt_px, stop_price=stp_px, tif=eff_tif, adaptive=eff_adaptive, override_fat_finger=eff_override or (entry_type == "MKT"))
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
            new_order_type=item.new_order_type,
            override_fat_finger=item.override_fat_finger,
            client_id=item.client_id,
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
        ok, msg = await runtime.ib_exec.cancel_order(body.order_id, client_id=body.client_id)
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
            positions = runtime.ib_exec.get_all_positions()
            pos = next((p for p in positions if p.symbol == sym), None)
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

    if act == "breakeven":
        moved = await runtime.ib_exec.move_stops_to_breakeven(sym) if use_ib else runtime.sim_exec.move_stops_to_breakeven(sym)
        return JSONResponse({"ok": True, "moved": moved})

    if act == "trail_prior_bar":
        ok, msg, res = await runtime.execute_trail_prior_bar(
            sym,
            runtime.active_tf,
            buffer=body.buffer,
            buffer_unit=body.buffer_unit,
            ratchet_only=False,
        )
        if not ok:
            return JSONResponse({"ok": False, "error": msg}, status_code=400)
        return JSONResponse({"ok": True, **res})

    if act == "cancel_all":
        cnt = await runtime.ib_exec.cancel_all(sym) if use_ib else runtime.sim_exec.cancel_all(sym)
        if runtime.auto_trails.pop(sym, None) is not None:
            runtime._emit_auto_trail_state(f"Auto-Trail stopped on {sym} (orders cancelled)", severity="warn")
        return JSONResponse({"ok": True, "cancelled": cnt})

    if act == "flatten":
        res = await runtime.ib_exec.flatten_and_cancel_all(sym) if use_ib else runtime.sim_exec.flatten_and_cancel_all(sym)
        if runtime.auto_trails.pop(sym, None) is not None:
            runtime._emit_auto_trail_state(f"Auto-Trail stopped on {sym} (flattened)", severity="warn")
        return JSONResponse({"ok": True, **res})

    raise HTTPException(status_code=400, detail=f"Unknown action: {act}")


@app.get("/api/order/auto-trail")
async def api_auto_trail_get() -> JSONResponse:
    return JSONResponse({"ok": True, "auto_trails": dict(runtime.auto_trails)})


@app.post("/api/order/auto-trail")
async def api_auto_trail_set(body: AutoTrailRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).upper()
    if not body.enabled:
        existed = runtime.auto_trails.pop(sym, None) is not None
        if existed:
            runtime._emit_auto_trail_state(f"Auto-Trail stopped for {sym}", severity="warn")
        return JSONResponse({"ok": True, "enabled": False, "auto_trails": dict(runtime.auto_trails)})

    use_ib = runtime.active_exec_target() == "ibkr"
    if use_ib and runtime.ib_exec.config.is_live_port and not runtime.risk_cfg.live_armed:
        return JSONResponse({"ok": False, "error": "Unlock Live first to arm Auto-Trail on Live TWS."}, status_code=400)

    if use_ib:
        await runtime.ib_exec.sync_open_orders(sym)
    positions = runtime.ib_exec.get_all_positions() if use_ib else runtime.sim_exec.get_all_positions()
    pos = next((p for p in positions if p.symbol == sym), None)
    if not pos or pos.qty == 0:
        return JSONResponse({"ok": False, "error": f"No open position in {sym} to Auto-Trail."}, status_code=400)

    exit_action = "SELL" if pos.qty > 0 else "BUY"
    open_orders = runtime.ib_exec.get_open_orders(sym) if use_ib else runtime.sim_exec.get_open_orders(sym)
    stops = [o for o in open_orders if o.order_type in ("STP", "STP LMT") and o.action.upper() == exit_action]
    if not stops:
        return JSONResponse({"ok": False, "error": f"No protective exit stop orders for {sym}."}, status_code=400)

    tf = normalize_tf(body.tf or runtime.active_tf)
    ser = runtime._ensure_series(sym, tf)
    pb = ser.prior_completed_bar()
    last_ts = int(pb["time"]) if pb else 0
    cfg = {
        "symbol": sym,
        "enabled": True,
        "tf": tf,
        "buffer": max(0.0, float(body.buffer or 0.0)),
        "buffer_unit": "pts" if str(body.buffer_unit).lower() in ("$", "pts") else "tks",
        "last_completed_ts": last_ts,
        "last_moved_price": None,
        "last_status": f"Armed on {tf} candle close",
    }
    runtime.auto_trails[sym] = cfg
    runtime._emit_auto_trail_state(
        f"Auto-Trail armed on {sym} ({tf}, buf {cfg['buffer']} {cfg['buffer_unit']})",
        severity="ok",
    )
    return JSONResponse({"ok": True, "enabled": True, "config": cfg, "auto_trails": dict(runtime.auto_trails)})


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


@app.post("/api/alerts/apply-focus-defaults")
async def api_alerts_apply_focus_defaults() -> JSONResponse:
    wl_name = "Focus" if "Focus" in runtime.store.list_watchlists() else runtime.active_watchlist
    syms = runtime.store.get_symbols(wl_name)
    board = build_focus_prep_board(syms, force_refresh=False)
    res = runtime.alerts.apply_focus_default_rules(wl_name, focus_board=board)
    # Automatically pin Focus list to live streaming pool so alerts fire in real time
    stream_added = False
    if wl_name not in runtime.store.streamed_watchlists:
        runtime.store.streamed_watchlists.append(wl_name)
        runtime.store.save()
        stream_added = True
    plan = runtime.schedule_stream_sync()
    return JSONResponse({
        "ok": True,
        "watchlist": wl_name,
        "added_or_updated": res["count"],
        "ids": res["ids"],
        "qqq_state": res["qqq_state"],
        "summary": res["summary"],
        "stream_added": stream_added,
        "stream_plan": plan,
        "health": runtime.get_health_payload(),
        "rules": runtime.alerts.list_rules(),
    })


@app.get("/api/indicators/config")
async def api_indicators_get(symbol: Optional[str] = None) -> JSONResponse:
    sym = (symbol or runtime.active_symbol).strip().upper().lstrip("/")
    return JSONResponse({
        "ok": True,
        "symbol": sym,
        "config": runtime.indicators.get_config(sym),
        "avwaps": runtime.indicators.get_avwaps(sym),
    })


@app.post("/api/indicators/config")
async def api_indicators_set(body: IndicatorConfigRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    cfg = runtime.indicators.update_config(
        symbol=sym,
        ma_configs=body.ma_configs,
        show_vwap=body.show_vwap,
        show_levels=body.show_levels,
        show_owl_volume=body.show_owl_volume,
        show_bid_ask=body.show_bid_ask,
        hide_past_labels=body.hide_past_labels,
        pine_indicators=body.pine_indicators,
        apply_as_default=body.apply_as_default,
    )
    return JSONResponse({
        "ok": True,
        "symbol": sym,
        "config": cfg,
        "chart": runtime.get_bars_payload(sym, runtime.active_tf),
    })


@app.post("/api/indicators/reset")
async def api_indicators_reset(body: IndicatorResetRequest) -> JSONResponse:
    sym = (body.symbol or runtime.active_symbol).strip().upper().lstrip("/")
    cfg = runtime.indicators.reset_symbol_config(sym)
    return JSONResponse({
        "ok": True,
        "symbol": sym,
        "config": cfg,
        "chart": runtime.get_bars_payload(sym, runtime.active_tf),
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


@app.get("/api/focus-prep")
async def api_focus_prep(refresh: int = 0, watchlist: str = "Focus") -> JSONResponse:
    wl_name = watchlist if watchlist in runtime.store.list_watchlists() else runtime.active_watchlist
    syms = runtime.store.get_symbols(wl_name)
    board = build_focus_prep_board(syms, force_refresh=bool(refresh))
    board["watchlist_name"] = wl_name
    return JSONResponse(board)


@app.post("/api/focus-prep/note")
async def api_focus_prep_note(body: FocusNoteRequest) -> JSONResponse:
    entry = save_focus_note(
        symbol=body.symbol,
        long_trigger=body.long_trigger,
        short_flip=body.short_flip,
        inverse_proxy=body.inverse_proxy,
        notes=body.notes,
        pinned=body.pinned,
    )
    return JSONResponse({"ok": True, "symbol": body.symbol.upper(), "entry": entry})


@app.get("/api/session/stopouts")
async def api_session_stopouts_get() -> JSONResponse:
    return JSONResponse({"ok": True, "session_stopouts": runtime.session_stopouts})


@app.post("/api/session/stopouts")
async def api_session_stopouts_post(body: StopoutActionRequest) -> JSONResponse:
    act = str(body.action or "inc").lower()
    if act == "reset":
        runtime.session_stopouts = 0
        runtime._counted_stopout_ids.clear()
    else:
        runtime.session_stopouts += 1
    runtime._enqueue_immediate({"type": "session_stopouts", "session_stopouts": runtime.session_stopouts})
    return JSONResponse({"ok": True, "session_stopouts": runtime.session_stopouts})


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
    parser.add_argument("--no-auto-connect", action="store_true", help="Do not auto-connect to TWS Live on startup")
    args = parser.parse_args()
    os.environ["PORT"] = str(args.port)
    runtime.auto_connect_ibkr = (not args.no_auto_connect) and (
        os.environ.get("LIVE_CHARTS_AUTO_CONNECT", "1").strip().lower() not in ("0", "false", "no")
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
