"""Microstructure & L2 order-flow detector suite anchored to structural levels.

All detectors are designed specifically for IBKR / Schwab aggregated Level 2 (MBP)
plus Tick-by-Tick trades (no MBO required). Probabilistic detectors (such as
Iceberg Reload) are explicitly marked `metrics["probabilistic"] = True`.
"""

from __future__ import annotations

from collections import deque
import math
import statistics
import time
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple

from .book_state import OrderBookState
from .config import InstrumentSpec, default_block_threshold, price_to_tick, tick_to_price
from .protocol import DetectorEvent, L2Snapshot, TradeTick


def compute_ofi(
    prev_bids: List[Tuple[float, float]],
    prev_asks: List[Tuple[float, float]],
    curr_bids: List[Tuple[float, float]],
    curr_asks: List[Tuple[float, float]],
    levels: int = 5,
) -> float:
    """Multi-level Cont-Kukanov-Stoikov (2014) Order Flow Imbalance (OFI).

    Measures net changes in the *resting* limit order book (bids improving or
    thickening minus asks improving or thickening), weighted lightly by depth.
    """
    k = min(levels, max(len(prev_bids), len(curr_bids), len(prev_asks), len(curr_asks)))
    total_ofi = 0.0
    for i in range(k):
        weight = 1.0 / (1.0 + 0.35 * i)
        pb, qb = prev_bids[i] if i < len(prev_bids) else (0.0, 0.0)
        cb, qcb = curr_bids[i] if i < len(curr_bids) else (0.0, 0.0)
        pa, qa = prev_asks[i] if i < len(prev_asks) else (0.0, 0.0)
        ca, qca = curr_asks[i] if i < len(curr_asks) else (0.0, 0.0)

        # Bid contribution e_b
        if cb > pb + 1e-12:
            e_b = qcb
        elif abs(cb - pb) <= 1e-12:
            e_b = qcb - qb
        else:
            e_b = -qb

        # Ask contribution e_a
        if ca > pa + 1e-12:
            e_a = -qa
        elif abs(ca - pa) <= 1e-12:
            e_a = qca - qa
        else:
            e_a = qca

        total_ofi += weight * (e_b - e_a)
    return total_ofi


class _WallTracker:
    """Tracks large resting walls to detect spoofing / pulling before fills."""

    def __init__(self) -> None:
        # (side, tick_idx) -> dict(first_ts_ns, peak_size, fills_near, price)
        self.active: Dict[Tuple[str, int], Dict[str, Any]] = {}


class _IcebergTracker:
    """Tracks fill-to-display ratio and reload events at each price level (probabilistic)."""

    def __init__(self) -> None:
        # (side, tick_idx) -> dict(init_display, cum_fills, last_display, reloads, last_ts_ns, min_seen)
        self.levels: Dict[Tuple[str, int], Dict[str, Any]] = {}


class MicrostructureEngine:
    """Rolling-window detector engine emitting normalized, rate-limited DetectorEvents."""

    def __init__(
        self,
        cooldown_sec: float = 8.0,
        max_events: int = 200,
        symbol_cooldown_sec: Optional[float] = None,
        delta_warmup_sec: int = 600,
        delta_cooldown_sec: float = 300.0,
    ) -> None:
        self.cooldown_ns = int(cooldown_sec * 1e9)
        eff_sym_cd = (
            float(symbol_cooldown_sec)
            if symbol_cooldown_sec is not None
            else (max(cooldown_sec, min(20.0, cooldown_sec * 2.5)) if cooldown_sec >= 2.0 else cooldown_sec)
        )
        self.symbol_cooldown_ns = int(eff_sym_cd * 1e9)
        self.delta_warmup_sec = max(10, int(delta_warmup_sec))
        self.delta_cooldown_ns = int(max(1.0, float(delta_cooldown_sec)) * 1e9)
        self.events: Deque[DetectorEvent] = deque(maxlen=max_events)

        # Per-symbol rolling state
        self._prev_bids: Dict[str, List[Tuple[float, float]]] = {}
        self._prev_asks: Dict[str, List[Tuple[float, float]]] = {}
        self._ofi_history: Dict[str, Deque[float]] = {}
        self._ofi_latest: Dict[str, Dict[str, float]] = {}

        # Trade rolling windows: (ts_ns, tick_idx, side, size, price)
        self._trade_win: Dict[str, Deque[Tuple[int, int, str, float, float]]] = {}
        # Level aggressive vol: (ts_ns, tick_idx, side, size)
        self._cooldowns: Dict[Tuple[str, str, int], int] = {}
        self._type_cooldowns: Dict[Tuple[str, str, str], int] = {}
        self.level_break_cooldown_ns = int(max(eff_sym_cd, 30.0 if cooldown_sec >= 2.0 else eff_sym_cd) * 1e9)
        self._level_break_cooldowns: Dict[Tuple[str, str], int] = {}

        # Wall & iceberg trackers
        self._walls: Dict[str, _WallTracker] = {}
        self._icebergs: Dict[str, _IcebergTracker] = {}

        # Swing / breakout tracking
        self._last_push: Dict[str, Dict[str, Any]] = {}
        self._breakout_state: Dict[str, Dict[str, Any]] = {}
        self._unfinished_seen: Dict[str, Dict[str, int]] = {}

        # Tape speed / print velocity tracking (1s buckets)
        self._speed_history: Dict[str, Deque[Tuple[int, float, float]]] = {}
        self._tape_latest: Dict[str, Dict[str, Any]] = {}
        self._imb3_latest: Dict[str, float] = {}
        self._tape_regime: Dict[str, Dict[str, Any]] = {}

        # Causal rolling 60s delta extreme tracking (1s buckets & 60m prior p98 baseline)
        self._delta_1s: Dict[str, Deque[List[float]]] = {}
        self._d60_hist: Dict[str, Deque[Tuple[int, float]]] = {}
        self._d60_p98_cache: Dict[str, Tuple[int, float, int]] = {}
        self._delta_cooldowns: Dict[Tuple[str, str], int] = {}
        self._climax_watch: Dict[str, Dict[str, Any]] = {}

    def reset_symbol(self, symbol: str) -> None:
        self._prev_bids.pop(symbol, None)
        self._prev_asks.pop(symbol, None)
        self._ofi_history.pop(symbol, None)
        self._ofi_latest.pop(symbol, None)
        self._trade_win.pop(symbol, None)
        self._walls.pop(symbol, None)
        self._icebergs.pop(symbol, None)
        self._last_push.pop(symbol, None)
        self._breakout_state.pop(symbol, None)
        self._unfinished_seen.pop(symbol, None)
        self._speed_history.pop(symbol, None)
        self._tape_latest.pop(symbol, None)
        self._imb3_latest.pop(symbol, None)
        self._tape_regime.pop(symbol, None)
        self._delta_1s.pop(symbol, None)
        self._d60_hist.pop(symbol, None)
        self._d60_p98_cache.pop(symbol, None)
        self._climax_watch.pop(symbol, None)
        self.events = deque((e for e in self.events if e.symbol != symbol), maxlen=self.events.maxlen)
        for k in [k for k in self._cooldowns if k[0] == symbol]:
            self._cooldowns.pop(k, None)
        for k in [k for k in self._type_cooldowns if k[0] == symbol]:
            self._type_cooldowns.pop(k, None)
        for k in [k for k in self._delta_cooldowns if k[0] == symbol]:
            self._delta_cooldowns.pop(k, None)
        for k in [k for k in self._level_break_cooldowns if k[0] == symbol]:
            self._level_break_cooldowns.pop(k, None)

    def _instrument_floors(self, spec: InstrumentSpec) -> Dict[str, float]:
        thr = default_block_threshold(spec)
        if spec.is_future:
            sym = spec.symbol.upper()
            return {
                "sweep_ticks": 4.0 if sym in ("NQ", "MNQ", "NNQ", "BTC", "MBT") else 3.0,
                "sweep_vol": max(12.0, 1.0 * thr),
                "ice_disp": max(3.0, 0.25 * thr),
                "ice_fills": max(15.0, 1.2 * thr),
                "wall_size": max(15.0, 1.5 * thr),
                "imb_lvl": max(15.0, 0.6 * thr),
                "abs_vol": max(25.0, 1.0 * thr),
                "d60_min": max(25.0, 2.5 * thr),
            }
        return {
            "sweep_ticks": 3.0,
            "sweep_vol": max(500.0, 0.15 * thr),
            "ice_disp": max(200.0, 0.05 * thr),
            "ice_fills": max(1000.0, 0.25 * thr),
            "wall_size": max(1000.0, 0.30 * thr),
            "imb_lvl": max(300.0, 0.06 * thr),
            "abs_vol": max(500.0, 0.10 * thr),
            "d60_min": max(2000.0, 0.50 * thr),
        }

    def _level_context(self, book: OrderBookState, price: float, tol_ticks: int = 4) -> str:
        # Check custom & auto-loaded price zones (Daily/1H MAs, Drendel Gaps, Custom) first
        for z in getattr(book, "zones", []) or []:
            if not z.get("enabled", True):
                continue
            tol = max(1, int(z.get("tol_ticks", tol_ticks))) * book.min_tick
            if float(z["low"]) - tol - 1e-9 <= price <= float(z["high"]) + tol + 1e-9:
                return str(z.get("label") or "")
        levels = book.get_all_levels()
        best_name = ""
        best_dist = tol_ticks * book.min_tick + 1e-9
        for name, lpx in levels.items():
            if lpx <= 0:
                continue
            d = abs(price - lpx)
            if d <= best_dist:
                best_dist = d
                best_name = name
        return best_name

    def _can_emit(self, symbol: str, event_type: str, bias: str, tick_idx: int, now_ns: int) -> bool:
        key = (symbol, event_type, tick_idx // 2)
        last = self._cooldowns.get(key, 0)
        if now_ns - last < self.cooldown_ns:
            return False
        tkey = (symbol, event_type, bias)
        last_type = self._type_cooldowns.get(tkey, 0)
        if now_ns - last_type < self.symbol_cooldown_ns:
            return False
        self._cooldowns[key] = now_ns
        self._type_cooldowns[tkey] = now_ns
        return True

    def _emit(
        self,
        book: OrderBookState,
        event_type: str,
        price: float,
        score: float,
        bias: str,
        summary: str,
        ts_ns: int,
        metrics: Optional[Dict[str, Any]] = None,
        force: bool = False,
    ) -> Optional[DetectorEvent]:
        tk = price_to_tick(price, book.min_tick)
        if not force and not self._can_emit(book.spec.symbol, event_type, bias, tk, ts_ns):
            return None
        ctx = self._level_context(book, price)
        ev = DetectorEvent(
            id=uuid.uuid4().hex[:10],
            ts_ns=int(ts_ns),
            symbol=book.spec.symbol,
            event_type=event_type,
            price=round(float(price), book.decimals),
            score=int(max(1, min(100, round(score)))),
            bias=bias,
            level_context=ctx,
            summary=summary,
            metrics=metrics or {},
        )
        self.events.append(ev)
        return ev

    def get_ofi(self, symbol: str) -> Dict[str, float]:
        return self._ofi_latest.get(symbol, {"ofi": 0.0, "ofi_z": 0.0, "ofi_ema": 0.0})

    def get_tape_metrics(
        self,
        symbol: str,
        spec: Optional[InstrumentSpec] = None,
        now_ns: Optional[int] = None,
    ) -> Dict[str, Any]:
        base = self._tape_latest.get(symbol)
        thr = default_block_threshold(spec) if spec is not None else 50.0
        if base is None:
            return {
                "prints_per_sec": 0.0,
                "vol_per_sec": 0.0,
                "speed_z": 0.0,
                "block_threshold": thr,
                "tape_regime": "NEUTRAL",
                "tape_regime_label": "",
                "tape_regime_detail": "",
            }
        out = {k: v for k, v in base.items() if k != "tape_regime_hold_until_ns"}
        out["block_threshold"] = thr
        hold_until = int(base.get("tape_regime_hold_until_ns", 0) or 0)
        ref_ns = int(now_ns) if now_ns is not None else time.time_ns()
        if (
            hold_until > 0
            and abs(ref_ns - hold_until) < 86_400_000_000_000
            and ref_ns > hold_until
        ):
            out["tape_regime"] = "NEUTRAL"
            out["tape_regime_label"] = ""
            out["tape_regime_detail"] = ""
        return out

    def get_recent_events(self, symbol: Optional[str] = None, limit: int = 50) -> List[DetectorEvent]:
        items = list(self.events)
        if symbol:
            items = [e for e in items if e.symbol == symbol]
        return items[-limit:]

    def on_l2_snapshot(self, book: OrderBookState, snap: L2Snapshot) -> List[DetectorEvent]:
        emitted: List[DetectorEvent] = []
        sym = book.spec.symbol
        now_ns = snap.ts_ns

        curr_bids = [(l.price, l.size) for l in snap.bids]
        curr_asks = [(l.price, l.size) for l in snap.asks]

        # 1. Cont-Kukanov-Stoikov Multi-Level OFI
        prev_bids = self._prev_bids.get(sym)
        prev_asks = self._prev_asks.get(sym)
        if prev_bids is not None and prev_asks is not None:
            raw_ofi = compute_ofi(prev_bids, prev_asks, curr_bids, curr_asks, levels=5)
            hist = self._ofi_history.setdefault(sym, deque(maxlen=120))
            hist.append(raw_ofi)
            prev_ema = self._ofi_latest.get(sym, {}).get("ofi_ema", 0.0)
            ofi_ema = 0.25 * raw_ofi + 0.75 * prev_ema
            if len(hist) >= 10:
                mean = sum(hist) / len(hist)
                var = sum((x - mean) ** 2 for x in hist) / len(hist)
                sd = math.sqrt(var)
                ofi_z = (raw_ofi - mean) / sd if sd > 1e-9 else 0.0
            else:
                ofi_z = 0.0
            self._ofi_latest[sym] = {
                "ofi": round(raw_ofi, 2),
                "ofi_z": round(max(-5.0, min(5.0, ofi_z)), 2),
                "ofi_ema": round(ofi_ema, 2),
            }
        self._prev_bids[sym] = curr_bids
        self._prev_asks[sym] = curr_asks

        # 1b. Smoothed top-3 resting book imbalance for Scenario C Tape Regime guard
        b3 = sum(sz for _, sz in curr_bids[:3])
        a3 = sum(sz for _, sz in curr_asks[:3])
        if (b3 + a3) > 0:
            raw_imb3 = (b3 - a3) / (b3 + a3)
            prev_imb3 = self._imb3_latest.get(sym, raw_imb3)
            self._imb3_latest[sym] = 0.35 * raw_imb3 + 0.65 * prev_imb3

        # 2. Spoofing / Wall Pull detection
        wall_ev = self._detect_wall_pull(book, snap, now_ns)
        if wall_ev:
            emitted.append(wall_ev)

        # 3. Iceberg display reload tracking (L2 side)
        self._update_iceberg_l2(book, snap, now_ns)

        return emitted

    def _detect_wall_pull(self, book: OrderBookState, snap: L2Snapshot, now_ns: int) -> Optional[DetectorEvent]:
        sym = book.spec.symbol
        wt = self._walls.setdefault(sym, _WallTracker())
        all_sizes = [l.size for l in snap.bids[:10]] + [l.size for l in snap.asks[:10]]
        if len(all_sizes) < 4:
            return None
        avg_sz = sum(all_sizes) / len(all_sizes)
        if avg_sz <= 0:
            return None

        bb = snap.bbo_bid
        ba = snap.bbo_ask
        if bb <= 0 or ba <= 0:
            return None

        floors = self._instrument_floors(book.spec)
        wall_floor = floors["wall_size"]

        cur_lookup: Dict[Tuple[str, int], float] = {}
        for side, levels in (("bid", snap.bids), ("ask", snap.asks)):
            for lvl in levels:
                tk = price_to_tick(lvl.price, book.min_tick)
                cur_lookup[(side, tk)] = lvl.size
                ref_px = bb if side == "bid" else ba
                dist_ticks = abs(lvl.price - ref_px) / book.min_tick
                if 1.0 <= dist_ticks <= 6.0 and lvl.size >= max(4.5 * avg_sz, wall_floor):
                    key = (side, tk)
                    existing = wt.active.get(key)
                    if existing is None:
                        wt.active[key] = {
                            "first_ts_ns": now_ns,
                            "peak_size": lvl.size,
                            "fills_near": 0.0,
                            "price": lvl.price,
                        }
                    else:
                        if lvl.size > existing["peak_size"]:
                            existing["peak_size"] = lvl.size

        # Evaluate tracked walls for sudden pulling with minimal fills
        to_remove: List[Tuple[str, int]] = []
        emitted: Optional[DetectorEvent] = None
        for key, info in list(wt.active.items()):
            side, tk = key
            age_sec = (now_ns - info["first_ts_ns"]) / 1e9
            cur_sz = cur_lookup.get(key, 0.0)
            peak = info["peak_size"]
            ref_px = bb if side == "bid" else ba
            dist_ticks = abs(info["price"] - ref_px) / book.min_tick

            if age_sec > 60.0:
                to_remove.append(key)
                continue

            if age_sec >= 2.0 and peak >= wall_floor and cur_sz <= 0.25 * peak and dist_ticks <= 3.0:
                fill_ratio = info["fills_near"] / peak if peak > 0 else 0.0
                if fill_ratio < 0.20:
                    bias = "bear" if side == "bid" else "bull"
                    mult = peak / max(avg_sz, 1.0)
                    sz_ratio = peak / max(wall_floor, 1.0)
                    score = min(
                        98.0,
                        64.0
                        + min(18.0, max(0.0, mult - 4.5) * 3.0)
                        + min(10.0, math.log1p(max(0.0, sz_ratio - 1.0)) * 5.0)
                        + (1.0 - fill_ratio) * 6.0,
                    )
                    emitted = self._emit(
                        book,
                        event_type="WALL_PULL",
                        price=info["price"],
                        score=score,
                        bias=bias,
                        summary=(
                            f"{side.upper()} wall pulled ({int(peak)} → {int(cur_sz)}, "
                            f"{fill_ratio*100:.0f}% filled)"
                        ),
                        ts_ns=now_ns,
                        metrics={
                            "side": side,
                            "peak_size": round(peak, 1),
                            "remaining_size": round(cur_sz, 1),
                            "fill_ratio": round(fill_ratio, 3),
                            "age_sec": round(age_sec, 1),
                        },
                    )
                to_remove.append(key)

        for k in to_remove:
            wt.active.pop(k, None)
        return emitted

    def _update_iceberg_l2(self, book: OrderBookState, snap: L2Snapshot, now_ns: int) -> None:
        sym = book.spec.symbol
        it = self._icebergs.setdefault(sym, _IcebergTracker())
        for side, levels in (("bid", snap.bids[:5]), ("ask", snap.asks[:5])):
            for lvl in levels:
                tk = price_to_tick(lvl.price, book.min_tick)
                key = (side, tk)
                rec = it.levels.get(key)
                if rec is None:
                    it.levels[key] = {
                        "init_display": max(lvl.size, 1.0),
                        "cum_fills": 0.0,
                        "last_display": lvl.size,
                        "min_seen": lvl.size,
                        "reloads": 0,
                        "last_ts_ns": now_ns,
                    }
                else:
                    # Detect reload: resting size dropped meaningfully then snapped back
                    if lvl.size < rec["min_seen"]:
                        rec["min_seen"] = lvl.size
                    if (
                        rec["cum_fills"] > 0
                        and rec["last_display"] <= 0.65 * rec["init_display"]
                        and lvl.size >= 0.85 * rec["init_display"]
                        and lvl.size > rec["last_display"] * 1.25
                    ):
                        rec["reloads"] += 1
                    rec["last_display"] = lvl.size
                    rec["last_ts_ns"] = now_ns

        # Prune stale entries (> 90s)
        cutoff = now_ns - 90_000_000_000
        for k in [k for k, v in it.levels.items() if v["last_ts_ns"] < cutoff]:
            it.levels.pop(k, None)

    def on_trade(self, book: OrderBookState, tick: TradeTick) -> List[DetectorEvent]:
        if tick.unreported or tick.size <= 0:
            return []
        emitted: List[DetectorEvent] = []
        sym = book.spec.symbol
        now_ns = tick.ts_ns
        tk = price_to_tick(tick.price, book.min_tick)

        tw = self._trade_win.setdefault(sym, deque(maxlen=4000))
        tw.append((now_ns, tk, tick.side, tick.size, tick.price))

        # Prune to 45s window
        cutoff = now_ns - 45_000_000_000
        while tw and tw[0][0] < cutoff:
            tw.popleft()

        # 0. Update 1s Tape Speed / Print Velocity & Scenario C Tape Regime metrics
        self._update_tape_speed(book, tw, now_ns)

        # Credit wall fills if trade hits tracked wall price
        wt = self._walls.get(sym)
        if wt:
            for side in ("bid", "ask"):
                rec = wt.active.get((side, tk))
                if rec is not None:
                    rec["fills_near"] += tick.size

        floors = self._instrument_floors(book.spec)

        # Credit iceberg fills
        it = self._icebergs.setdefault(sym, _IcebergTracker())
        ice_side = "bid" if tick.side == "sell" else "ask"
        ice_rec = it.levels.get((ice_side, tk))
        if ice_rec is not None:
            ice_rec["cum_fills"] += tick.size
            fill_to_disp = ice_rec["cum_fills"] / max(ice_rec["init_display"], 1.0)
            if (
                ice_rec["init_display"] >= floors["ice_disp"]
                and ice_rec["cum_fills"] >= floors["ice_fills"]
                and fill_to_disp >= 3.0
                and ice_rec["reloads"] >= 3
            ):
                bias = "bull" if ice_side == "bid" else "bear"
                fill_ratio = ice_rec["cum_fills"] / max(floors["ice_fills"], 1.0)
                score = min(
                    96.0,
                    64.0
                    + min(16.0, (fill_to_disp - 3.0) * 5.0)
                    + min(16.0, (ice_rec["reloads"] - 3) * 4.0 + math.log1p(max(0.0, fill_ratio - 1.0)) * 5.0),
                )
                ev = self._emit(
                    book,
                    event_type="ICEBERG",
                    price=tick.price,
                    score=score,
                    bias=bias,
                    summary=(
                        f"Probabilistic {ice_side.upper()} iceberg "
                        f"({fill_to_disp:.1f}x fill/disp, {ice_rec['reloads']} reloads)"
                    ),
                    ts_ns=now_ns,
                    metrics={
                        "side": ice_side,
                        "probabilistic": True,
                        "fill_to_display": round(fill_to_disp, 2),
                        "reloads": ice_rec["reloads"],
                        "cum_fills": round(ice_rec["cum_fills"], 1),
                        "init_display": round(ice_rec["init_display"], 1),
                    },
                )
                if ev:
                    emitted.append(ev)

        # 3. Stop Run / Sweep (3+ consecutive ticks cleared within <= 300ms)
        sw = self._detect_sweep(book, tw, now_ns)
        if sw:
            emitted.append(sw)

        # 4. Absorption (10s window at price P)
        ab = self._detect_absorption(book, tw, now_ns, tk, tick)
        if ab:
            emitted.append(ab)

        # 5. Stacked Diagonal Imbalance (3+ strictly consecutive ticks >= 3:1 near current trade)
        imb = self._detect_stacked_imbalance(book, now_ns, focus_tk=tk)
        if imb:
            emitted.append(imb)

        # 6. Exhaustion & CVD Divergence
        exh = self._detect_exhaustion(book, tw, now_ns)
        if exh:
            emitted.append(exh)

        # 7. Initiative Breakout & Trapped Traders
        br = self._detect_breakout_and_trapped(book, tw, now_ns, tick)
        if br:
            emitted.extend(br)

        # 8. Unfinished Business at HOD / LOD
        ub = self._detect_unfinished_business(book, now_ns)
        if ub:
            emitted.append(ub)

        # 9. Institutional Block Print
        bp = self._detect_block_print(book, tick)
        if bp:
            emitted.append(bp)

        # 10. Tape Speed Surge (print velocity acceleration)
        ts_ev = self._detect_tape_surge(book, tw, now_ns)
        if ts_ev:
            emitted.append(ts_ev)

        # 11. Causal 60s Delta Extreme (Exhaustion / Mean-Reversion Watch)
        de = self._detect_delta_extreme(book, tick, now_ns)
        if de:
            emitted.append(de)

        # 12. Futures-only armed reversal confirmation (10s flow flip 3–45s after climax)
        cr = self._check_climax_reversal(book, tw, tick, now_ns)
        if cr:
            emitted.append(cr)

        return emitted

    def _update_tape_speed(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
    ) -> None:
        sym = book.spec.symbol
        spec = book.spec
        cut_1s = now_ns - 1_000_000_000
        cut_10s = now_ns - 10_000_000_000
        prints_1s = 0.0
        vol_1s = 0.0
        prints_10s = 0.0
        buy_10s = 0.0
        sell_10s = 0.0
        first_px_10s = 0.0
        last_px_10s = 0.0
        for ts, _, side, sz, px in reversed(tw):
            if ts < cut_10s:
                break
            if last_px_10s == 0.0:
                last_px_10s = px
            first_px_10s = px
            prints_10s += 1.0
            if side == "buy":
                buy_10s += sz
            elif side == "sell":
                sell_10s += sz
            if ts >= cut_1s:
                prints_1s += 1.0
                vol_1s += sz

        sec_bucket = now_ns // 1_000_000_000
        hist = self._speed_history.setdefault(sym, deque(maxlen=60))
        if hist and hist[-1][0] == sec_bucket:
            hist[-1] = (sec_bucket, prints_1s, vol_1s)
        else:
            hist.append((sec_bucket, prints_1s, vol_1s))

        if len(hist) >= 6:
            prior = [p for _, p, _ in list(hist)[:-1]]
            mean_p = sum(prior) / len(prior)
            var_p = sum((x - mean_p) ** 2 for x in prior) / len(prior)
            sd_p = math.sqrt(var_p)
            speed_z = (prints_1s - mean_p) / sd_p if sd_p > 1e-6 else (3.5 if prints_1s > mean_p * 2.5 and prints_1s >= 8 else 0.0)
            mean_p10 = mean_p * 10.0
        else:
            speed_z = 0.0
            mean_p10 = 0.0

        # Scenario C Tape Regime Guard (STRONG TAPE · DON'T SHORT / WEAK TAPE · DON'T LONG)
        thr = default_block_threshold(spec)
        vol_10s = buy_10s + sell_10s
        b_frac = buy_10s / vol_10s if vol_10s > 0 else 0.5
        dp_10s = (last_px_10s - first_px_10s) if (first_px_10s > 0 and last_px_10s > 0) else 0.0
        min_v10 = max(12.0, 1.2 * thr) if spec.is_future else max(500.0, 0.15 * thr)
        min_p10 = max(8.0, 1.4 * mean_p10) if mean_p10 > 0 else 8.0
        min_disp = 3.0 * book.min_tick
        imb3 = self._imb3_latest.get(sym, 0.0)
        ofi_z = self._ofi_latest.get(sym, {}).get("ofi_z", 0.0)

        is_strong = (
            vol_10s >= min_v10
            and prints_10s >= min_p10
            and b_frac >= 0.70
            and dp_10s >= min_disp
            and (imb3 >= 0.15 or ofi_z >= 0.8)
        )
        is_weak = (
            vol_10s >= min_v10
            and prints_10s >= min_p10
            and b_frac <= 0.30
            and -dp_10s >= min_disp
            and (imb3 <= -0.15 or ofi_z <= -0.8)
        )

        cur_reg = self._tape_regime.get(sym)
        if is_strong:
            cur_reg = {
                "regime": "STRONG",
                "label": "STRONG TAPE · DON'T SHORT",
                "detail": f"{b_frac*100:.0f}% BUY · {int(vol_10s)} vol · {int(prints_10s)}p/10s · {dp_10s:+.{book.decimals}f} · Bk {imb3:+.2f}",
                "hold_until_ns": now_ns + 8_000_000_000,
            }
            self._tape_regime[sym] = cur_reg
        elif is_weak:
            cur_reg = {
                "regime": "WEAK",
                "label": "WEAK TAPE · DON'T LONG",
                "detail": f"{(1.0-b_frac)*100:.0f}% SELL · {int(vol_10s)} vol · {int(prints_10s)}p/10s · {dp_10s:+.{book.decimals}f} · Bk {imb3:+.2f}",
                "hold_until_ns": now_ns + 8_000_000_000,
            }
            self._tape_regime[sym] = cur_reg
        elif cur_reg and now_ns > int(cur_reg.get("hold_until_ns", 0)):
            cur_reg = {"regime": "NEUTRAL", "label": "", "detail": "", "hold_until_ns": 0}
            self._tape_regime[sym] = cur_reg
        elif cur_reg is None:
            cur_reg = {"regime": "NEUTRAL", "label": "", "detail": "", "hold_until_ns": 0}

        self._tape_latest[sym] = {
            "prints_per_sec": round(prints_1s, 1),
            "vol_per_sec": round(vol_1s, 1),
            "speed_z": round(max(-5.0, min(8.0, speed_z)), 2),
            "block_threshold": thr,
            "tape_regime": cur_reg["regime"],
            "tape_regime_label": cur_reg["label"],
            "tape_regime_detail": cur_reg["detail"],
            "tape_regime_hold_until_ns": int(cur_reg["hold_until_ns"]),
        }

    def _detect_block_print(self, book: OrderBookState, tick: TradeTick) -> Optional[DetectorEvent]:
        thr = default_block_threshold(book.spec)
        if tick.size < thr:
            return None
        ratio = tick.size / max(thr, 1.0)
        bias = "bull" if tick.side == "buy" else ("bear" if tick.side == "sell" else "neutral")
        score = min(98.0, 76.0 + min(18.0, ratio * 6.0))
        if self._level_context(book, tick.price):
            score = min(98.0, score + 6.0)
        side_txt = tick.side.upper() if tick.side in ("buy", "sell") else "CROSS"
        return self._emit(
            book,
            event_type="BLOCK_PRINT",
            price=tick.price,
            score=score,
            bias=bias,
            summary=f"Large {side_txt} block print ({int(tick.size)} vs ≥{int(thr)})",
            ts_ns=tick.ts_ns,
            metrics={"size": round(tick.size, 1), "threshold": thr, "ratio": round(ratio, 2)},
        )

    def _detect_tape_surge(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
    ) -> Optional[DetectorEvent]:
        sym = book.spec.symbol
        cur = self._tape_latest.get(sym)
        if not cur:
            return None
        pps = cur["prints_per_sec"]
        sz = cur["speed_z"]
        if pps < 8.0 or sz < 3.0:
            return None
        cut_1s = now_ns - 1_000_000_000
        bvol = 0.0
        svol = 0.0
        last_px = book.last_price
        for ts, _, side, vol, px in reversed(tw):
            if ts < cut_1s:
                break
            last_px = px
            if side == "buy":
                bvol += vol
            elif side == "sell":
                svol += vol
        total = bvol + svol
        if total <= 0:
            return None
        buy_frac = bvol / total
        if buy_frac >= 0.70:
            bias = "bull"
            dom_pct = buy_frac * 100.0
        elif buy_frac <= 0.30:
            bias = "bear"
            dom_pct = (1.0 - buy_frac) * 100.0
        else:
            return None
        score = min(96.0, 78.0 + min(18.0, (sz - 3.0) * 5.0))
        return self._emit(
            book,
            event_type="TAPE_SURGE",
            price=last_px,
            score=score,
            bias=bias,
            summary=f"Tape surge {pps:.0f}p/s ({sz:+.1f}σ, {dom_pct:.0f}% {bias.upper()} vol)",
            ts_ns=now_ns,
            metrics={"prints_per_sec": pps, "vol_per_sec": cur["vol_per_sec"], "speed_z": sz, "dom_pct": round(dom_pct, 1)},
        )

    def _detect_sweep(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
    ) -> Optional[DetectorEvent]:
        cutoff = now_ns - 300_000_000  # 300 ms
        buy_ticks = set()
        sell_ticks = set()
        buy_vol = 0.0
        sell_vol = 0.0
        last_buy_px = 0.0
        last_sell_px = 0.0
        for ts, tk, side, sz, px in reversed(tw):
            if ts < cutoff:
                break
            if side == "buy":
                buy_ticks.add(tk)
                buy_vol += sz
                if last_buy_px == 0.0:
                    last_buy_px = px
            elif side == "sell":
                sell_ticks.add(tk)
                sell_vol += sz
                if last_sell_px == 0.0:
                    last_sell_px = px

        floors = self._instrument_floors(book.spec)
        min_ticks = int(floors["sweep_ticks"])
        min_vol = floors["sweep_vol"]

        if len(buy_ticks) >= min_ticks and buy_vol >= min_vol and buy_vol >= 2.5 * max(sell_vol, 1.0):
            vol_ratio = buy_vol / max(min_vol, 1.0)
            score = min(
                98.0,
                62.0
                + min(18.0, (len(buy_ticks) - min_ticks) * 5.0)
                + min(18.0, math.log1p(max(0.0, vol_ratio - 1.0)) * 9.0),
            )
            return self._emit(
                book,
                event_type="SWEEP",
                price=last_buy_px,
                score=score,
                bias="bull",
                summary=f"BUY sweep across {len(buy_ticks)} ticks ({int(buy_vol)} vol in ≤300ms)",
                ts_ns=now_ns,
                metrics={"ticks_cleared": len(buy_ticks), "volume": round(buy_vol, 1), "direction": "up"},
            )
        if len(sell_ticks) >= min_ticks and sell_vol >= min_vol and sell_vol >= 2.5 * max(buy_vol, 1.0):
            vol_ratio = sell_vol / max(min_vol, 1.0)
            score = min(
                98.0,
                62.0
                + min(18.0, (len(sell_ticks) - min_ticks) * 5.0)
                + min(18.0, math.log1p(max(0.0, vol_ratio - 1.0)) * 9.0),
            )
            return self._emit(
                book,
                event_type="SWEEP",
                price=last_sell_px,
                score=score,
                bias="bear",
                summary=f"SELL sweep across {len(sell_ticks)} ticks ({int(sell_vol)} vol in ≤300ms)",
                ts_ns=now_ns,
                metrics={"ticks_cleared": len(sell_ticks), "volume": round(sell_vol, 1), "direction": "down"},
            )
        return None

    def _detect_absorption(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
        focus_tk: int,
        tick: TradeTick,
    ) -> Optional[DetectorEvent]:
        cutoff = now_ns - 12_000_000_000  # 12s rolling window
        vol_by_tk_buy: Dict[int, float] = {}
        vol_by_tk_sell: Dict[int, float] = {}
        min_tk = 10**12
        max_tk = -1
        for ts, tk, side, sz, _ in reversed(tw):
            if ts < cutoff:
                break
            min_tk = min(min_tk, tk)
            max_tk = max(max_tk, tk)
            if side == "buy":
                vol_by_tk_buy[tk] = vol_by_tk_buy.get(tk, 0.0) + sz
            elif side == "sell":
                vol_by_tk_sell[tk] = vol_by_tk_sell.get(tk, 0.0) + sz

        totals = [vol_by_tk_buy.get(k, 0.0) + vol_by_tk_sell.get(k, 0.0) for k in set(vol_by_tk_buy) | set(vol_by_tk_sell)]
        if len(totals) < 3:
            return None
        med = statistics.median(totals)
        if med <= 0:
            return None

        floors = self._instrument_floors(book.spec)
        abs_floor = floors["abs_vol"]

        # Seller absorption (bullish): heavy aggressive sells hitting bid at focus_tk, price holds >= focus_tk
        sell_at = vol_by_tk_sell.get(focus_tk, 0.0)
        resting_bid = book.bids.get(focus_tk, 0.0)
        if sell_at >= 2.5 * med and sell_at >= abs_floor and (book.best_bid_tick is None or book.best_bid_tick >= focus_tk) and resting_bid > 0:
            ratio = sell_at / med
            score = min(97.0, 56.0 + ratio * 7.0)
            return self._emit(
                book,
                event_type="ABSORPTION",
                price=tick.price,
                score=score,
                bias="bull",
                summary=f"Bid absorption: {int(sell_at)} sold into {int(resting_bid)} resting ({ratio:.1f}x med)",
                ts_ns=now_ns,
                metrics={"side": "bid", "agg_volume": round(sell_at, 1), "median_level_vol": round(med, 1), "ratio": round(ratio, 2)},
            )

        # Buyer absorption (bearish): heavy aggressive buys lifting ask at focus_tk, price stalls <= focus_tk
        buy_at = vol_by_tk_buy.get(focus_tk, 0.0)
        resting_ask = book.asks.get(focus_tk, 0.0)
        if buy_at >= 2.5 * med and buy_at >= abs_floor and (book.best_ask_tick is None or book.best_ask_tick <= focus_tk) and resting_ask > 0:
            ratio = buy_at / med
            score = min(97.0, 56.0 + ratio * 7.0)
            return self._emit(
                book,
                event_type="ABSORPTION",
                price=tick.price,
                score=score,
                bias="bear",
                summary=f"Ask absorption: {int(buy_at)} bought into {int(resting_ask)} resting ({ratio:.1f}x med)",
                ts_ns=now_ns,
                metrics={"side": "ask", "agg_volume": round(buy_at, 1), "median_level_vol": round(med, 1), "ratio": round(ratio, 2)},
            )
        return None

    def _detect_stacked_imbalance(
        self,
        book: OrderBookState,
        now_ns: int,
        focus_tk: Optional[int] = None,
    ) -> Optional[DetectorEvent]:
        fp = book.get_rolling_footprint(now_ns=now_ns, window_sec=20.0)
        if len(fp) < 3:
            return None
        sorted_tks = sorted(fp.keys())

        imb_floor = self._instrument_floors(book.spec)["imb_lvl"]

        def _collect_runs(is_bull: bool) -> List[List[int]]:
            runs: List[List[int]] = []
            cur: List[int] = []
            for tk in sorted_tks:
                if is_bull:
                    buy_here = fp[tk][0]
                    sell_below = fp.get(tk - 1, (0.0, 0.0))[1]
                    qualifies = buy_here >= imb_floor and buy_here >= 3.0 * max(sell_below, 1.0)
                else:
                    sell_here = fp[tk][1]
                    buy_above = fp.get(tk + 1, (0.0, 0.0))[0]
                    qualifies = sell_here >= imb_floor and sell_here >= 3.0 * max(buy_above, 1.0)
                if qualifies:
                    if cur and tk == cur[-1] + 1:
                        cur.append(tk)
                    else:
                        if len(cur) >= 3:
                            runs.append(cur)
                        cur = [tk]
                else:
                    if len(cur) >= 3:
                        runs.append(cur)
                    cur = []
            if len(cur) >= 3:
                runs.append(cur)
            return runs

        def _pick_run(runs: List[List[int]]) -> Optional[List[int]]:
            for r in runs:
                if focus_tk is None or (r[0] - 2 <= focus_tk <= r[-1] + 2):
                    return r
            return None

        bull_match = _pick_run(_collect_runs(is_bull=True))
        if bull_match:
            emit_tk = focus_tk if (focus_tk is not None and bull_match[0] <= focus_tk <= bull_match[-1]) else bull_match[-1]
            px = tick_to_price(emit_tk, book.min_tick, book.decimals)
            return self._emit(
                book,
                event_type="IMBALANCE",
                price=px,
                score=min(95.0, 60.0 + len(bull_match) * 8.0),
                bias="bull",
                summary=f"Stacked BUY diagonal imbalance ({len(bull_match)} levels ≥3:1)",
                ts_ns=now_ns,
                metrics={"stacked_levels": len(bull_match), "direction": "buy"},
            )

        bear_match = _pick_run(_collect_runs(is_bull=False))
        if bear_match:
            emit_tk = focus_tk if (focus_tk is not None and bear_match[0] <= focus_tk <= bear_match[-1]) else bear_match[0]
            px = tick_to_price(emit_tk, book.min_tick, book.decimals)
            return self._emit(
                book,
                event_type="IMBALANCE",
                price=px,
                score=min(95.0, 60.0 + len(bear_match) * 8.0),
                bias="bear",
                summary=f"Stacked SELL diagonal imbalance ({len(bear_match)} levels ≥3:1)",
                ts_ns=now_ns,
                metrics={"stacked_levels": len(bear_match), "direction": "sell"},
            )
        return None

    def _detect_exhaustion(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
    ) -> Optional[DetectorEvent]:
        if len(tw) < 20:
            return None
        # Split rolling 30s into earlier half (prior push) and recent half (new push)
        cutoff = now_ns - 30_000_000_000
        mid_ts = now_ns - 15_000_000_000
        early_hi = -1.0
        early_lo = 1e18
        early_buy = 0.0
        early_sell = 0.0
        late_hi = -1.0
        late_lo = 1e18
        late_buy = 0.0
        late_sell = 0.0

        for ts, _, side, sz, px in tw:
            if ts < cutoff:
                continue
            if ts < mid_ts:
                early_hi = max(early_hi, px)
                early_lo = min(early_lo, px)
                if side == "buy":
                    early_buy += sz
                elif side == "sell":
                    early_sell += sz
            else:
                late_hi = max(late_hi, px)
                late_lo = min(late_lo, px)
                if side == "buy":
                    late_buy += sz
                elif side == "sell":
                    late_sell += sz

        if early_hi <= 0 or late_hi <= 0:
            return None

        # Bearish exhaustion: higher high on >30% lower aggressive buy volume + weaker CVD delta
        early_delta = early_buy - early_sell
        late_delta = late_buy - late_sell
        if late_hi > early_hi and early_buy >= 30 and late_buy <= 0.70 * early_buy and late_delta < early_delta:
            drop_pct = (1.0 - late_buy / early_buy) * 100.0
            return self._emit(
                book,
                event_type="EXHAUSTION",
                price=late_hi,
                score=min(94.0, 58.0 + drop_pct * 0.5),
                bias="bear",
                summary=f"Buyers faded at new high (buy vol -{drop_pct:.0f}%, CVD diverging)",
                ts_ns=now_ns,
                metrics={"prior_vol": round(early_buy, 1), "push_vol": round(late_buy, 1), "drop_pct": round(drop_pct, 1)},
            )

        # Bullish exhaustion: lower low on >30% lower aggressive sell volume + improving CVD delta
        if late_lo < early_lo and early_sell >= 30 and late_sell <= 0.70 * early_sell and late_delta > early_delta:
            drop_pct = (1.0 - late_sell / early_sell) * 100.0
            return self._emit(
                book,
                event_type="EXHAUSTION",
                price=late_lo,
                score=min(94.0, 58.0 + drop_pct * 0.5),
                bias="bull",
                summary=f"Sellers faded at new low (sell vol -{drop_pct:.0f}%, CVD diverging)",
                ts_ns=now_ns,
                metrics={"prior_vol": round(early_sell, 1), "push_vol": round(late_sell, 1), "drop_pct": round(drop_pct, 1)},
            )
        return None

    def _detect_breakout_and_trapped(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
        tick: TradeTick,
    ) -> List[DetectorEvent]:
        out: List[DetectorEvent] = []
        sym = book.spec.symbol
        levels = book.get_all_levels()
        watch_keys = ("EP_D1H", "EP_D1L", "PMH", "PML", "PDH", "PDL", "ONH", "ONL", "VAH", "VAL")

        # Compare last 5s volume vs avg 5s slice across window
        recent_cut = now_ns - 5_000_000_000
        recent_vol = sum(sz for ts, _, _, sz, _ in tw if ts >= recent_cut)
        older_vol = sum(sz for ts, _, _, sz, _ in tw if ts < recent_cut)
        avg_5s = older_vol / 8.0 if older_vol > 0 else 0.0

        bs = self._breakout_state.get(sym)
        if bs is not None:
            age_sec = (now_ns - bs["ts_ns"]) / 1e9
            lvl_px = bs["level_price"]
            direction = bs["direction"]
            snap_buf = 2.0 * book.min_tick
            if age_sec > 20.0:
                self._breakout_state.pop(sym, None)
                bs = None
            elif age_sec >= 0.5 and direction == "up" and tick.price <= lvl_px - snap_buf:
                ev = self._emit(
                    book,
                    event_type="TRAPPED_TRADERS",
                    price=tick.price,
                    score=84,
                    bias="bear",
                    summary=f"Failed breakout above {bs['level_name']} ({lvl_px:.{book.decimals}f}) — trapped longs",
                    ts_ns=now_ns,
                    metrics={"level_name": bs["level_name"], "level_price": lvl_px, "break_vol": bs["break_vol"]},
                )
                if ev:
                    out.append(ev)
                    self._level_break_cooldowns[(sym, bs["level_name"])] = now_ns
                self._breakout_state.pop(sym, None)
                bs = None
            elif age_sec >= 0.5 and direction == "down" and tick.price >= lvl_px + snap_buf:
                ev = self._emit(
                    book,
                    event_type="TRAPPED_TRADERS",
                    price=tick.price,
                    score=84,
                    bias="bull",
                    summary=f"Failed breakdown below {bs['level_name']} ({lvl_px:.{book.decimals}f}) — trapped shorts",
                    ts_ns=now_ns,
                    metrics={"level_name": bs["level_name"], "level_price": lvl_px, "break_vol": bs["break_vol"]},
                )
                if ev:
                    out.append(ev)
                    self._level_break_cooldowns[(sym, bs["level_name"])] = now_ns
                self._breakout_state.pop(sym, None)
                bs = None

        if bs is None and avg_5s > 0 and recent_vol >= 1.5 * avg_5s and recent_vol >= 20:
            prev_px = book.prev_price or tick.price
            for k in watch_keys:
                lpx = levels.get(k)
                if lpx is None or lpx <= 0:
                    continue
                last_lvl_cd = self._level_break_cooldowns.get((sym, k), 0)
                if (now_ns - last_lvl_cd) < self.level_break_cooldown_ns:
                    continue
                if prev_px <= lpx < tick.price:
                    self._breakout_state[sym] = {
                        "ts_ns": now_ns,
                        "level_name": k,
                        "level_price": lpx,
                        "direction": "up",
                        "break_vol": round(recent_vol, 1),
                    }
                    ev = self._emit(
                        book,
                        event_type="INITIATIVE_BREAKOUT",
                        price=tick.price,
                        score=min(94.0, 62.0 + (recent_vol / avg_5s) * 10.0),
                        bias="bull",
                        summary=f"Initiative breakout above {k} ({recent_vol / avg_5s:.1f}x vol)",
                        ts_ns=now_ns,
                        metrics={"level_name": k, "level_price": lpx, "vol_ratio": round(recent_vol / avg_5s, 2)},
                    )
                    if ev:
                        out.append(ev)
                        self._level_break_cooldowns[(sym, k)] = now_ns
                    break
                if prev_px >= lpx > tick.price:
                    self._breakout_state[sym] = {
                        "ts_ns": now_ns,
                        "level_name": k,
                        "level_price": lpx,
                        "direction": "down",
                        "break_vol": round(recent_vol, 1),
                    }
                    ev = self._emit(
                        book,
                        event_type="INITIATIVE_BREAKOUT",
                        price=tick.price,
                        score=min(94.0, 62.0 + (recent_vol / avg_5s) * 10.0),
                        bias="bear",
                        summary=f"Initiative breakdown below {k} ({recent_vol / avg_5s:.1f}x vol)",
                        ts_ns=now_ns,
                        metrics={"level_name": k, "level_price": lpx, "vol_ratio": round(recent_vol / avg_5s, 2)},
                    )
                    if ev:
                        out.append(ev)
                        self._level_break_cooldowns[(sym, k)] = now_ns
                    break
        return out

    def _detect_unfinished_business(self, book: OrderBookState, now_ns: int) -> Optional[DetectorEvent]:
        sym = book.spec.symbol
        seen = self._unfinished_seen.setdefault(sym, {})
        if book.hod > 0:
            ht = price_to_tick(book.hod, book.min_tick)
            hp = book.profile.get(ht)
            if hp and hp[0] >= 5 and hp[1] >= 5 and seen.get("hod") != ht:
                seen["hod"] = ht
                return self._emit(
                    book,
                    event_type="UNFINISHED_BUSINESS",
                    price=book.hod,
                    score=64,
                    bias="neutral",
                    summary=f"Unfinished high at {book.hod:.{book.decimals}f} (B:{int(hp[1])} / A:{int(hp[0])})",
                    ts_ns=now_ns,
                    metrics={"extreme": "HOD", "buy_vol": round(hp[0], 1), "sell_vol": round(hp[1], 1)},
                )
        if book.lod > 0:
            lt = price_to_tick(book.lod, book.min_tick)
            lp = book.profile.get(lt)
            if lp and lp[0] >= 5 and lp[1] >= 5 and seen.get("lod") != lt:
                seen["lod"] = lt
                return self._emit(
                    book,
                    event_type="UNFINISHED_BUSINESS",
                    price=book.lod,
                    score=64,
                    bias="neutral",
                    summary=f"Unfinished low at {book.lod:.{book.decimals}f} (B:{int(lp[1])} / A:{int(lp[0])})",
                    ts_ns=now_ns,
                    metrics={"extreme": "LOD", "buy_vol": round(lp[0], 1), "sell_vol": round(lp[1], 1)},
                )
        return None

    def _detect_delta_extreme(
        self,
        book: OrderBookState,
        tick: TradeTick,
        now_ns: int,
    ) -> Optional[DetectorEvent]:
        if tick.side not in ("buy", "sell"):
            return None
        sym = book.spec.symbol
        sec_bucket = int(now_ns // 1_000_000_000)
        delta = float(tick.size) if tick.side == "buy" else -float(tick.size)

        dq = self._delta_1s.setdefault(sym, deque(maxlen=3700))
        hist = self._d60_hist.setdefault(sym, deque(maxlen=3600))

        if dq and int(dq[-1][0]) < sec_bucket:
            prev_sec = int(dq[-1][0])
            d60_prev = sum(d for s, d, _ in dq if prev_sec - 59 <= int(s) <= prev_sec)
            hist.append((prev_sec, abs(d60_prev)))
            cut_hist = sec_bucket - 3600
            while hist and hist[0][0] < cut_hist:
                hist.popleft()

        if dq and int(dq[-1][0]) == sec_bucket:
            dq[-1][1] += delta
            dq[-1][2] += float(tick.size)
        else:
            dq.append([float(sec_bucket), delta, float(tick.size)])

        cut_dq = sec_bucket - 120
        while dq and int(dq[0][0]) < cut_dq:
            dq.popleft()

        if len(hist) < self.delta_warmup_sec:
            return None

        cached = self._d60_p98_cache.get(sym)
        if cached is None or sec_bucket - cached[0] >= 5:
            vals = sorted(v for _, v in hist)
            idx = min(len(vals) - 1, max(0, int(0.98 * (len(vals) - 1))))
            p98 = float(vals[idx])
            n_samples = len(vals)
            self._d60_p98_cache[sym] = (sec_bucket, p98, n_samples)
        else:
            _, p98, n_samples = cached

        d60 = sum(d for s, d, _ in dq if sec_bucket - 59 <= int(s) <= sec_bucket)
        d60_min = self._instrument_floors(book.spec)["d60_min"]
        if p98 <= 0.0 or abs(d60) < max(p98, d60_min):
            return None

        # Counter-trend exhaustion / mean-reversion watch bias
        bias = "bear" if d60 > 0 else "bull"
        cd_key = (sym, bias)
        last_cd = self._delta_cooldowns.get(cd_key, 0)
        if now_ns - last_cd < self.delta_cooldown_ns:
            return None
        self._delta_cooldowns[cd_key] = now_ns

        ratio = abs(d60) / max(p98, 1.0)
        score = min(96.0, 82.0 + min(14.0, (ratio - 1.0) * 14.0))
        if d60 > 0:
            summary = f"Heavy buying surge (60s net +{d60:.0f}) — watching 45s for sellers to step in"
        else:
            summary = f"Heavy selling surge (60s net {d60:.0f}) — watching 45s for buyers to step in"
        ev = self._emit(
            book,
            event_type="DELTA_EXTREME",
            price=tick.price,
            score=score,
            bias=bias,
            summary=summary,
            ts_ns=now_ns,
            metrics={
                "d60": round(d60, 1),
                "p98": round(p98, 1),
                "ratio": round(ratio, 2),
                "warmup_samples": n_samples,
                "mean_rev_watch": True,
            },
            force=True,
        )
        if ev is not None and book.spec.is_future:
            self._climax_watch[sym] = {
                "ts_ns": now_ns,
                "bias": bias,
                "climax_price": float(tick.price),
                "d60": round(d60, 1),
                "p98": round(p98, 1),
            }
        return ev

    def _check_climax_reversal(
        self,
        book: OrderBookState,
        tw: Deque[Tuple[int, int, str, float, float]],
        tick: TradeTick,
        now_ns: int,
    ) -> Optional[DetectorEvent]:
        """Futures-only confirmation that sellers/buyers took over 3–45s after a heavy 60s surge."""
        if not book.spec.is_future:
            return None
        sym = book.spec.symbol
        watch = self._climax_watch.get(sym)
        if watch is None:
            return None
        age_sec = (now_ns - watch["ts_ns"]) / 1e9
        if age_sec > 45.0:
            self._climax_watch.pop(sym, None)
            return None
        if age_sec < 3.0:
            return None

        cut_10s = now_ns - 10_000_000_000
        buy_10 = 0.0
        sell_10 = 0.0
        for ts, _, side, sz, _ in reversed(tw):
            if ts < cut_10s:
                break
            if side == "buy":
                buy_10 += sz
            elif side == "sell":
                sell_10 += sz

        tot_10 = buy_10 + sell_10
        if tot_10 < 5.0:
            return None
        buy_frac_10 = buy_10 / tot_10

        if watch["bias"] == "bear" and buy_frac_10 <= 0.40:
            self._climax_watch.pop(sym, None)
            return self._emit(
                book,
                event_type="CLIMAX_REVERSAL",
                price=tick.price,
                score=92.0,
                bias="bear",
                summary=(
                    f"Buying exhausted — sellers taking over "
                    f"({(1.0 - buy_frac_10) * 100:.0f}% selling in last 10s, {age_sec:.0f}s after climax)"
                ),
                ts_ns=now_ns,
                metrics={
                    "climax_d60": watch["d60"],
                    "climax_price": watch["climax_price"],
                    "wait_sec": round(age_sec, 1),
                    "buy_frac_10s": round(buy_frac_10, 3),
                    "vol_10s": round(tot_10, 1),
                    "futures_only": True,
                },
                force=True,
            )
        if watch["bias"] == "bull" and buy_frac_10 >= 0.60:
            self._climax_watch.pop(sym, None)
            return self._emit(
                book,
                event_type="CLIMAX_REVERSAL",
                price=tick.price,
                score=92.0,
                bias="bull",
                summary=(
                    f"Selling exhausted — buyers taking over "
                    f"({buy_frac_10 * 100:.0f}% buying in last 10s, {age_sec:.0f}s after climax)"
                ),
                ts_ns=now_ns,
                metrics={
                    "climax_d60": watch["d60"],
                    "climax_price": watch["climax_price"],
                    "wait_sec": round(age_sec, 1),
                    "buy_frac_10s": round(buy_frac_10, 3),
                    "vol_10s": round(tot_10, 1),
                    "futures_only": True,
                },
                force=True,
            )
        return None
