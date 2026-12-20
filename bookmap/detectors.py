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
    ) -> None:
        self.cooldown_ns = int(cooldown_sec * 1e9)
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

        # Wall & iceberg trackers
        self._walls: Dict[str, _WallTracker] = {}
        self._icebergs: Dict[str, _IcebergTracker] = {}

        # Swing / breakout tracking
        self._last_push: Dict[str, Dict[str, Any]] = {}
        self._breakout_state: Dict[str, Dict[str, Any]] = {}
        self._unfinished_seen: Dict[str, Dict[str, int]] = {}

        # Tape speed / print velocity tracking (1s buckets)
        self._speed_history: Dict[str, Deque[Tuple[int, float, float]]] = {}
        self._tape_latest: Dict[str, Dict[str, float]] = {}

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
        self.events = deque((e for e in self.events if e.symbol != symbol), maxlen=self.events.maxlen)
        for k in [k for k in self._cooldowns if k[0] == symbol]:
            self._cooldowns.pop(k, None)

    def _level_context(self, book: OrderBookState, price: float, tol_ticks: int = 4) -> str:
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

    def _can_emit(self, symbol: str, event_type: str, tick_idx: int, now_ns: int) -> bool:
        key = (symbol, event_type, tick_idx // 2)
        last = self._cooldowns.get(key, 0)
        if now_ns - last < self.cooldown_ns:
            return False
        self._cooldowns[key] = now_ns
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
        if not force and not self._can_emit(book.spec.symbol, event_type, tk, ts_ns):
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

    def get_tape_metrics(self, symbol: str, spec: Optional[InstrumentSpec] = None) -> Dict[str, float]:
        base = self._tape_latest.get(symbol)
        thr = default_block_threshold(spec) if spec is not None else 50.0
        if base is None:
            return {
                "prints_per_sec": 0.0,
                "vol_per_sec": 0.0,
                "speed_z": 0.0,
                "block_threshold": thr,
            }
        return {**base, "block_threshold": thr}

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

        cur_lookup: Dict[Tuple[str, int], float] = {}
        for side, levels in (("bid", snap.bids), ("ask", snap.asks)):
            for lvl in levels:
                tk = price_to_tick(lvl.price, book.min_tick)
                cur_lookup[(side, tk)] = lvl.size
                ref_px = bb if side == "bid" else ba
                dist_ticks = abs(lvl.price - ref_px) / book.min_tick
                if 1.0 <= dist_ticks <= 6.0 and lvl.size >= 3.5 * avg_sz:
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

            if age_sec >= 2.0 and cur_sz <= 0.25 * peak and dist_ticks <= 3.0:
                fill_ratio = info["fills_near"] / peak if peak > 0 else 0.0
                if fill_ratio < 0.20:
                    bias = "bear" if side == "bid" else "bull"
                    score = min(98.0, 62.0 + (peak / avg_sz) * 5.0 + (1.0 - fill_ratio) * 15.0)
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

        # 0. Update 1s Tape Speed / Print Velocity metrics
        self._update_tape_speed(sym, tw, now_ns, book.spec)

        # Credit wall fills if trade hits tracked wall price
        wt = self._walls.get(sym)
        if wt:
            for side in ("bid", "ask"):
                rec = wt.active.get((side, tk))
                if rec is not None:
                    rec["fills_near"] += tick.size

        # Credit iceberg fills
        it = self._icebergs.setdefault(sym, _IcebergTracker())
        ice_side = "bid" if tick.side == "sell" else "ask"
        ice_rec = it.levels.get((ice_side, tk))
        if ice_rec is not None:
            ice_rec["cum_fills"] += tick.size
            fill_to_disp = ice_rec["cum_fills"] / max(ice_rec["init_display"], 1.0)
            if fill_to_disp >= 2.5 and ice_rec["reloads"] >= 2:
                bias = "bull" if ice_side == "bid" else "bear"
                score = min(96.0, 58.0 + fill_to_disp * 6.0 + ice_rec["reloads"] * 5.0)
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

        # 5. Stacked Diagonal Imbalance (3+ consecutive ticks >= 3:1)
        imb = self._detect_stacked_imbalance(book, now_ns)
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

        return emitted

    def _update_tape_speed(
        self,
        sym: str,
        tw: Deque[Tuple[int, int, str, float, float]],
        now_ns: int,
        spec: InstrumentSpec,
    ) -> None:
        cut_1s = now_ns - 1_000_000_000
        prints_1s = 0.0
        vol_1s = 0.0
        for ts, _, _, sz, _ in reversed(tw):
            if ts < cut_1s:
                break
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
        else:
            speed_z = 0.0

        self._tape_latest[sym] = {
            "prints_per_sec": round(prints_1s, 1),
            "vol_per_sec": round(vol_1s, 1),
            "speed_z": round(max(-5.0, min(8.0, speed_z)), 2),
            "block_threshold": default_block_threshold(spec),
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

        if len(buy_ticks) >= 3 and buy_vol >= 2.0 * max(sell_vol, 1.0):
            score = min(98.0, 55.0 + len(buy_ticks) * 8.0 + min(20.0, buy_vol / 10.0))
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
        if len(sell_ticks) >= 3 and sell_vol >= 2.0 * max(buy_vol, 1.0):
            score = min(98.0, 55.0 + len(sell_ticks) * 8.0 + min(20.0, sell_vol / 10.0))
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

        # Seller absorption (bullish): heavy aggressive sells hitting bid at focus_tk, price holds >= focus_tk
        sell_at = vol_by_tk_sell.get(focus_tk, 0.0)
        resting_bid = book.bids.get(focus_tk, 0.0)
        if sell_at >= 2.5 * med and sell_at >= 25 and (book.best_bid_tick is None or book.best_bid_tick >= focus_tk) and resting_bid > 0:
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
        if buy_at >= 2.5 * med and buy_at >= 25 and (book.best_ask_tick is None or book.best_ask_tick <= focus_tk) and resting_ask > 0:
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

    def _detect_stacked_imbalance(self, book: OrderBookState, now_ns: int) -> Optional[DetectorEvent]:
        fp = book.get_rolling_footprint()
        if len(fp) < 4:
            return None
        sorted_tks = sorted(fp.keys())
        bull_run: List[int] = []
        bear_run: List[int] = []

        for tk in sorted_tks:
            buy_here = fp[tk][0]
            sell_below = fp.get(tk - 1, (0.0, 0.0))[1]
            if buy_here >= 15 and buy_here >= 3.0 * max(sell_below, 1.0):
                bull_run.append(tk)
            else:
                if len(bull_run) >= 3:
                    break
                bull_run.clear()

        if len(bull_run) >= 3:
            px = tick_to_price(bull_run[-1], book.min_tick, book.decimals)
            return self._emit(
                book,
                event_type="IMBALANCE",
                price=px,
                score=min(95.0, 60.0 + len(bull_run) * 8.0),
                bias="bull",
                summary=f"Stacked BUY diagonal imbalance ({len(bull_run)} levels ≥3:1)",
                ts_ns=now_ns,
                metrics={"stacked_levels": len(bull_run), "direction": "buy"},
            )

        for tk in sorted_tks:
            sell_here = fp[tk][1]
            buy_above = fp.get(tk + 1, (0.0, 0.0))[0]
            if sell_here >= 15 and sell_here >= 3.0 * max(buy_above, 1.0):
                bear_run.append(tk)
            else:
                if len(bear_run) >= 3:
                    break
                bear_run.clear()

        if len(bear_run) >= 3:
            px = tick_to_price(bear_run[0], book.min_tick, book.decimals)
            return self._emit(
                book,
                event_type="IMBALANCE",
                price=px,
                score=min(95.0, 60.0 + len(bear_run) * 8.0),
                bias="bear",
                summary=f"Stacked SELL diagonal imbalance ({len(bear_run)} levels ≥3:1)",
                ts_ns=now_ns,
                metrics={"stacked_levels": len(bear_run), "direction": "sell"},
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
                summary=f"Bull exhaustion at new high (buy vol -{drop_pct:.0f}%, CVD diverging)",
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
                summary=f"Bear exhaustion at new low (sell vol -{drop_pct:.0f}%, CVD diverging)",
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
            if age_sec > 20.0:
                self._breakout_state.pop(sym, None)
            elif direction == "up" and tick.price <= lvl_px - book.min_tick:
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
                self._breakout_state.pop(sym, None)
            elif direction == "down" and tick.price >= lvl_px + book.min_tick:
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
                self._breakout_state.pop(sym, None)

        if avg_5s > 0 and recent_vol >= 1.5 * avg_5s and recent_vol >= 20:
            prev_px = book.prev_price or tick.price
            for k in watch_keys:
                lpx = levels.get(k)
                if lpx is None or lpx <= 0:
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
