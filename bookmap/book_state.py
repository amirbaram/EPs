"""Integer-tick OrderBook state, aggressor classification, pull/stack delta, Volume Profile & VWAP."""

from __future__ import annotations

from collections import deque
import math
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from .config import InstrumentSpec, price_to_tick, tick_to_price
from .protocol import BookLevel, L2Snapshot, TradeTick


def classify_trade_side(
    price: float,
    prev_price: Optional[float],
    best_bid: float,
    best_ask: float,
    prev_side: str = "unknown",
) -> str:
    """Quote-Rule + Lee-Ready tick-test aggressor classifier.

    Uses live L2 top-of-book (`domBids[0]`, `domAsks[0]`) so IBKR only needs
    1 Tick-by-Tick slot (`AllLast`/`Last`) per symbol instead of 2.
    """
    p = float(price)
    if best_bid > 0 and best_ask > 0 and best_ask >= best_bid:
        if p >= best_ask:
            return "buy"
        if p <= best_bid:
            return "sell"
        mid = 0.5 * (best_bid + best_ask)
        if p > mid + 1e-12:
            return "buy"
        if p < mid - 1e-12:
            return "sell"

    # Lee-Ready tick test fallback
    if prev_price is not None and prev_price > 0:
        if p > prev_price + 1e-12:
            return "buy"
        if p < prev_price - 1e-12:
            return "sell"
    if prev_side in ("buy", "sell"):
        return prev_side
    return "unknown"


class OrderBookState:
    """Maintains L2 order book, rolling pull/stack delta, footprint, volume profile & VWAP.

    All price-indexed maps use exact integer tick keys (`round(price / min_tick)`)
    to eliminate floating-point key collisions.
    """

    def __init__(
        self,
        spec: InstrumentSpec,
        pull_stack_window_sec: float = 5.0,
        heatmap_history_len: int = 2400,
    ) -> None:
        self.spec = spec
        self.min_tick = spec.min_tick
        self.decimals = spec.price_decimals
        self.pull_stack_window_ns = int(pull_stack_window_sec * 1e9)
        self.heatmap_history_len = int(heatmap_history_len)

        # Exact integer-tick maps: tick_idx -> resting size
        self.bids: Dict[int, float] = {}
        self.asks: Dict[int, float] = {}

        # Rolling pull/stack delta history: (ts_ns, side, tick_idx, delta_size)
        self._ps_events: Deque[Tuple[int, str, int, float]] = deque()
        self._ps_bid_sum: Dict[int, float] = {}
        self._ps_ask_sum: Dict[int, float] = {}

        # Session Volume Profile & Footprint per tick_idx: [buy_vol, sell_vol, total_vol]
        self.profile: Dict[int, List[float]] = {}
        self.total_volume: float = 0.0
        self.cvd: float = 0.0
        self.last_price: float = 0.0
        self.prev_price: Optional[float] = None
        self.prev_side: str = "unknown"
        self.hod: float = 0.0
        self.lod: float = 0.0
        self.open_price: float = 0.0

        # Online VWAP & variance (volume-weighted Welford)
        self._vwap_pv: float = 0.0
        self._vwap_p2v: float = 0.0
        self._vwap_v: float = 0.0

        # Cached profile levels
        self.poc_tick: Optional[int] = None
        self.vah_tick: Optional[int] = None
        self.val_tick: Optional[int] = None
        self._profile_dirty: bool = False

        # Heatmap history ring buffer & trade history
        self.heatmap_columns: Deque[Dict[str, Any]] = deque(maxlen=self.heatmap_history_len)
        self.recent_trades: Deque[TradeTick] = deque(maxlen=4000)

        # Last update timestamps
        self.last_l2_ts_ns: int = 0
        self.last_trade_ts_ns: int = 0
        self.source: str = "sim"
        self.structural_levels: Dict[str, float] = {}
        self.zones: List[Dict[str, Any]] = []

        # Rolling footprint window for diagonal imbalance (last 60s)
        self._recent_fp_events: Deque[Tuple[int, int, str, float]] = deque()

    def reset_session(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self._ps_events.clear()
        self._ps_bid_sum.clear()
        self._ps_ask_sum.clear()
        self.profile.clear()
        self.total_volume = 0.0
        self.cvd = 0.0
        self.hod = 0.0
        self.lod = 0.0
        self.open_price = 0.0
        self._vwap_pv = 0.0
        self._vwap_p2v = 0.0
        self._vwap_v = 0.0
        self.poc_tick = None
        self.vah_tick = None
        self.val_tick = None
        self._profile_dirty = False
        self.heatmap_columns.clear()
        self.recent_trades.clear()
        self._recent_fp_events.clear()
        self.last_price = 0.0
        self.source = "sim"

    def _to_tick(self, price: float) -> int:
        return price_to_tick(price, self.min_tick)

    def _to_price(self, tick_idx: int) -> float:
        return tick_to_price(tick_idx, self.min_tick, self.decimals)

    @property
    def best_bid_tick(self) -> Optional[int]:
        return max(self.bids) if self.bids else None

    @property
    def best_ask_tick(self) -> Optional[int]:
        return min(self.asks) if self.asks else None

    @property
    def best_bid(self) -> float:
        t = self.best_bid_tick
        return self._to_price(t) if t is not None else 0.0

    @property
    def best_ask(self) -> float:
        t = self.best_ask_tick
        return self._to_price(t) if t is not None else 0.0

    @property
    def mid_price(self) -> float:
        bb, ba = self.best_bid, self.best_ask
        if bb > 0 and ba > 0:
            return round(0.5 * (bb + ba), self.decimals + 1)
        return self.last_price or bb or ba

    def _prune_pull_stack(self, now_ns: int) -> None:
        cutoff = now_ns - self.pull_stack_window_ns
        while self._ps_events and self._ps_events[0][0] < cutoff:
            _, side, tick, delta = self._ps_events.popleft()
            target = self._ps_bid_sum if side == "bid" else self._ps_ask_sum
            new_val = target.get(tick, 0.0) - delta
            if abs(new_val) < 1e-9:
                target.pop(tick, None)
            else:
                target[tick] = new_val

    def _record_ps_diff(self, now_ns: int, side: str, old_map: Dict[int, float], new_map: Dict[int, float]) -> None:
        target = self._ps_bid_sum if side == "bid" else self._ps_ask_sum
        all_ticks = set(old_map.keys()) | set(new_map.keys())
        for tick in all_ticks:
            diff = new_map.get(tick, 0.0) - old_map.get(tick, 0.0)
            if abs(diff) > 1e-9:
                self._ps_events.append((now_ns, side, tick, diff))
                val = target.get(tick, 0.0) + diff
                if abs(val) < 1e-9:
                    target.pop(tick, None)
                else:
                    target[tick] = val

    def apply_l2_snapshot(
        self,
        bids: List[BookLevel],
        asks: List[BookLevel],
        ts_ns: Optional[int] = None,
        source: str = "ibkr",
        record_history: bool = True,
    ) -> L2Snapshot:
        now_ns = int(ts_ns or time.time_ns())
        self.last_l2_ts_ns = now_ns
        self.source = source

        new_bids: Dict[int, float] = {}
        for lvl in bids:
            if lvl.price <= 0 or lvl.size <= 0:
                continue
            tk = self._to_tick(lvl.price)
            new_bids[tk] = new_bids.get(tk, 0.0) + float(lvl.size)

        new_asks: Dict[int, float] = {}
        for lvl in asks:
            if lvl.price <= 0 or lvl.size <= 0:
                continue
            tk = self._to_tick(lvl.price)
            new_asks[tk] = new_asks.get(tk, 0.0) + float(lvl.size)

        # Prevent crossed books in display snapshot while preserving best levels
        if self.bids or self.asks:
            self._record_ps_diff(now_ns, "bid", self.bids, new_bids)
            self._record_ps_diff(now_ns, "ask", self.asks, new_asks)
        self._prune_pull_stack(now_ns)

        self.bids = new_bids
        self.asks = new_asks

        sorted_bids = [
            BookLevel(price=self._to_price(t), size=round(new_bids[t], 2))
            for t in sorted(new_bids.keys(), reverse=True)
        ]
        sorted_asks = [
            BookLevel(price=self._to_price(t), size=round(new_asks[t], 2))
            for t in sorted(new_asks.keys())
        ]

        bb = sorted_bids[0].price if sorted_bids else 0.0
        ba = sorted_asks[0].price if sorted_asks else 0.0

        ps_bids = {
            f"{self._to_price(t):.{self.decimals}f}": round(v, 2)
            for t, v in self._ps_bid_sum.items()
            if abs(v) >= 0.5
        }
        ps_asks = {
            f"{self._to_price(t):.{self.decimals}f}": round(v, 2)
            for t, v in self._ps_ask_sum.items()
            if abs(v) >= 0.5
        }

        snap = L2Snapshot(
            ts_ns=now_ns,
            symbol=self.spec.symbol,
            source=source,
            bids=sorted_bids,
            asks=sorted_asks,
            bbo_bid=bb,
            bbo_ask=ba,
            pull_stack_bids=ps_bids,
            pull_stack_asks=ps_asks,
        )

        if record_history:
            self.heatmap_columns.append(
                {
                    "ts_ns": now_ns,
                    "bbo_bid": bb,
                    "bbo_ask": ba,
                    "bids": [[l.price, l.size] for l in sorted_bids],
                    "asks": [[l.price, l.size] for l in sorted_asks],
                }
            )
        return snap

    def apply_trade(
        self,
        price: float,
        size: float,
        ts_ns: Optional[int] = None,
        side: Optional[str] = None,
        unreported: bool = False,
        source: str = "ibkr",
        exchange: str = "",
    ) -> TradeTick:
        now_ns = int(ts_ns or time.time_ns())
        px = self._to_price(self._to_tick(price))
        sz = float(size)

        if side in ("buy", "sell"):
            resolved_side = side
        else:
            resolved_side = classify_trade_side(
                price=px,
                prev_price=self.prev_price,
                best_bid=self.best_bid,
                best_ask=self.best_ask,
                prev_side=self.prev_side,
            )

        tick = TradeTick(
            ts_ns=now_ns,
            symbol=self.spec.symbol,
            source=source,
            price=px,
            size=sz,
            side=resolved_side,
            unreported=bool(unreported),
            exchange=exchange,
        )

        # Unreported dark-pool/late prints MUST NOT corrupt live CVD, footprint, or detectors
        if unreported:
            return tick

        self.last_trade_ts_ns = now_ns
        self.prev_price = self.last_price if self.last_price > 0 else px
        self.last_price = px
        if resolved_side in ("buy", "sell"):
            self.prev_side = resolved_side

        if self.open_price <= 0:
            self.open_price = px
        if self.hod <= 0 or px > self.hod:
            self.hod = px
        if self.lod <= 0 or px < self.lod:
            self.lod = px

        tk = self._to_tick(px)
        bucket = self.profile.get(tk)
        if bucket is None:
            bucket = [0.0, 0.0, 0.0]
            self.profile[tk] = bucket

        if resolved_side == "buy":
            bucket[0] += sz
            self.cvd += sz
        elif resolved_side == "sell":
            bucket[1] += sz
            self.cvd -= sz
        bucket[2] += sz

        self.total_volume += sz
        self._vwap_pv += px * sz
        self._vwap_p2v += (px * px) * sz
        self._vwap_v += sz
        self._profile_dirty = True

        self.recent_trades.append(tick)

        # Maintain 60s rolling footprint for diagonal imbalances (LIVE trades only — never backfill!)
        if source != "ibkr_hist":
            self._recent_fp_events.append((now_ns, tk, resolved_side, sz))
            cutoff = now_ns - 60_000_000_000
            while self._recent_fp_events and self._recent_fp_events[0][0] < cutoff:
                self._recent_fp_events.popleft()

        return tick

    def seed_session_vwap_from_bars(
        self,
        bars_5m: List[Dict[str, Any]],
        cutoff_ts_s: Optional[int] = None,
    ) -> int:
        """Seed full-session VWAP/variance & HOD/LOD from 5m bars using the exact ET session boundary.

        Resets accumulators first so re-hydrating never double-counts. Bars whose 5m window ends
        after `cutoff_ts_s` are excluded from VWAP so subsequent live/backfill ticks extend cleanly.
        """
        if not bars_5m:
            return 0
        try:
            from live_charts.bar_cache import _session_date_et
        except Exception:
            import datetime as _dt
            from zoneinfo import ZoneInfo as _ZoneInfo

            _et = _ZoneInfo("America/New_York")

            def _session_date_et(ts_sec: int, is_future: bool) -> _dt.date:
                d_et = _dt.datetime.fromtimestamp(int(ts_sec), tz=_et)
                return (d_et + _dt.timedelta(hours=6) if is_future else d_et - _dt.timedelta(hours=4)).date()

        valid_bars = []
        for b in bars_5m:
            try:
                t = int(b.get("time") or 0)
                if t <= 0:
                    continue
                hi = float(b.get("high") or 0.0)
                lo = float(b.get("low") or 0.0)
                cl = float(b.get("close") or 0.0)
                if hi <= 0 or lo <= 0 or cl <= 0:
                    continue
                op = float(b.get("open") or cl)
                vol = max(0.0, float(b.get("volume") or 0.0))
                sd = _session_date_et(t, is_future=self.spec.is_future)
                valid_bars.append((t, sd, op, hi, lo, cl, vol))
            except Exception:
                continue
        if not valid_bars:
            return 0

        valid_bars.sort(key=lambda x: x[0])
        latest_day = max(x[1] for x in valid_bars)
        sess_bars = [x for x in valid_bars if x[1] == latest_day]
        if not sess_bars:
            return 0

        self._vwap_pv = 0.0
        self._vwap_p2v = 0.0
        self._vwap_v = 0.0

        seeded = 0
        for t, _sd, op, hi, lo, cl, vol in sess_bars:
            if self.open_price <= 0 and op > 0:
                self.open_price = op
            if self.hod <= 0 or hi > self.hod:
                self.hod = hi
            if self.lod <= 0 or lo < self.lod:
                self.lod = lo
            if cutoff_ts_s is not None and (t + 300) > int(cutoff_ts_s):
                continue
            typ = (hi + lo + cl) / 3.0
            if vol > 0.0:
                self._vwap_pv += typ * vol
                self._vwap_p2v += (typ * typ) * vol
                self._vwap_v += vol
                seeded += 1
        return seeded

    def compute_vwap(self) -> Dict[str, float]:
        if self._vwap_v <= 0:
            ref = self.mid_price
            return {"vwap": ref, "vwap_p1": ref, "vwap_m1": ref, "vwap_p2": ref, "vwap_m2": ref}
        vwap = self._vwap_pv / self._vwap_v
        var = max(0.0, (self._vwap_p2v / self._vwap_v) - (vwap * vwap))
        sd = math.sqrt(var)
        return {
            "vwap": round(vwap, self.decimals),
            "vwap_p1": round(vwap + sd, self.decimals),
            "vwap_m1": round(vwap - sd, self.decimals),
            "vwap_p2": round(vwap + 2 * sd, self.decimals),
            "vwap_m2": round(vwap - 2 * sd, self.decimals),
        }

    def recompute_value_area(self, pct: float = 0.70) -> Tuple[Optional[float], Optional[float], Optional[float]]:
        if not self.profile or self.total_volume <= 0:
            return None, None, None
        if not self._profile_dirty and self.poc_tick is not None:
            return (
                self._to_price(self.poc_tick),
                self._to_price(self.vah_tick) if self.vah_tick is not None else None,
                self._to_price(self.val_tick) if self.val_tick is not None else None,
            )

        sorted_ticks = sorted(self.profile.keys())
        poc_tk = max(sorted_ticks, key=lambda t: self.profile[t][2])
        target_vol = self.total_volume * pct

        low_idx = sorted_ticks.index(poc_tk)
        high_idx = low_idx
        acc_vol = self.profile[poc_tk][2]

        while acc_vol < target_vol and (low_idx > 0 or high_idx < len(sorted_ticks) - 1):
            next_up_vol = self.profile[sorted_ticks[high_idx + 1]][2] if high_idx < len(sorted_ticks) - 1 else -1.0
            next_dn_vol = self.profile[sorted_ticks[low_idx - 1]][2] if low_idx > 0 else -1.0
            if next_up_vol >= next_dn_vol and high_idx < len(sorted_ticks) - 1:
                high_idx += 1
                acc_vol += self.profile[sorted_ticks[high_idx]][2]
            elif low_idx > 0:
                low_idx -= 1
                acc_vol += self.profile[sorted_ticks[low_idx]][2]
            else:
                break

        self.poc_tick = poc_tk
        self.val_tick = sorted_ticks[low_idx]
        self.vah_tick = sorted_ticks[high_idx]
        self._profile_dirty = False
        return (
            self._to_price(self.poc_tick),
            self._to_price(self.vah_tick),
            self._to_price(self.val_tick),
        )

    def get_all_levels(self) -> Dict[str, float]:
        """Return merged structural levels (session + external EPs/PDH/PDL levels)."""
        levels = dict(self.structural_levels)
        vwap_info = self.compute_vwap()
        if vwap_info["vwap"] > 0:
            levels["VWAP"] = vwap_info["vwap"]
            levels["VWAP+1"] = vwap_info["vwap_p1"]
            levels["VWAP-1"] = vwap_info["vwap_m1"]
        poc, vah, val = self.recompute_value_area()
        if poc is not None:
            levels["POC"] = poc
        if vah is not None:
            levels["VAH"] = vah
        if val is not None:
            levels["VAL"] = val
        if self.hod > 0:
            levels["HOD"] = round(self.hod, self.decimals)
        if self.lod > 0:
            levels["LOD"] = round(self.lod, self.decimals)
        # Auto-anchor whole & half dollar psychological levels for equities
        if not self.spec.is_future:
            ref = self.last_price or self.mid_price
            if ref > 0:
                whole = round(ref, 0)
                half = math.floor(ref) + 0.50
                if abs(ref - (math.floor(ref) - 0.50)) < abs(ref - half):
                    half = math.floor(ref) - 0.50
                elif abs(ref - (math.floor(ref) + 1.50)) < abs(ref - half):
                    half = math.floor(ref) + 1.50
                levels.setdefault("WHOLE", round(whole, self.decimals))
                if half > 0:
                    levels.setdefault("HALF", round(half, self.decimals))
        return levels

    def get_grouped_snapshot(self, group_ticks: int = 1) -> Dict[str, Any]:
        """Aggregate L2 book, pull/stack delta, and profile by tick grouping factor."""
        g = max(1, int(group_ticks))
        step = self.min_tick * g

        def _grp_bid(tk: int) -> int:
            return (tk // g) * g

        def _grp_ask(tk: int) -> int:
            return ((tk + g - 1) // g) * g

        g_bids: Dict[int, float] = {}
        g_ps_b: Dict[int, float] = {}
        for tk, sz in self.bids.items():
            gtk = _grp_bid(tk)
            g_bids[gtk] = g_bids.get(gtk, 0.0) + sz
        for tk, dv in self._ps_bid_sum.items():
            gtk = _grp_bid(tk)
            g_ps_b[gtk] = g_ps_b.get(gtk, 0.0) + dv

        g_asks: Dict[int, float] = {}
        g_ps_a: Dict[int, float] = {}
        for tk, sz in self.asks.items():
            gtk = _grp_ask(tk)
            g_asks[gtk] = g_asks.get(gtk, 0.0) + sz
        for tk, dv in self._ps_ask_sum.items():
            gtk = _grp_ask(tk)
            g_ps_a[gtk] = g_ps_a.get(gtk, 0.0) + dv

        g_prof: Dict[int, List[float]] = {}
        for tk, (bv, sv, tv) in self.profile.items():
            gtk = _grp_bid(tk)
            row = g_prof.get(gtk)
            if row is None:
                g_prof[gtk] = [bv, sv, tv]
            else:
                row[0] += bv
                row[1] += sv
                row[2] += tv

        # Rolling 60-second delta-at-price (who just got trapped at THIS test of the level)
        g_delta_60s: Dict[int, float] = {}
        for tk, (bv, sv) in self.get_rolling_footprint().items():
            gtk = _grp_bid(tk)
            g_delta_60s[gtk] = g_delta_60s.get(gtk, 0.0) + (bv - sv)

        return {
            "group_ticks": g,
            "step": round(step, self.decimals + 1),
            "bids": [[self._to_price(t), round(g_bids[t], 2)] for t in sorted(g_bids.keys(), reverse=True)],
            "asks": [[self._to_price(t), round(g_asks[t], 2)] for t in sorted(g_asks.keys())],
            "pull_stack_bids": {
                f"{self._to_price(t):.{self.decimals}f}": round(v, 2)
                for t, v in g_ps_b.items()
                if abs(v) >= 0.5
            },
            "pull_stack_asks": {
                f"{self._to_price(t):.{self.decimals}f}": round(v, 2)
                for t, v in g_ps_a.items()
                if abs(v) >= 0.5
            },
            "delta_60s": {
                f"{self._to_price(t):.{self.decimals}f}": round(v, 1)
                for t, v in g_delta_60s.items()
                if abs(v) >= 0.5
            },
            "profile": [
                [self._to_price(t), round(v[0], 1), round(v[1], 1), round(v[2], 1)]
                for t, v in sorted(g_prof.items())
            ],
        }

    def get_rolling_footprint(self, now_ns: Optional[int] = None, window_sec: float = 60.0) -> Dict[int, Tuple[float, float]]:
        """Return {tick_idx: (buy_vol, sell_vol)} for the active rolling window."""
        cutoff = (int(now_ns) - int(window_sec * 1e9)) if now_ns is not None else None
        fp: Dict[int, List[float]] = {}
        for ts, tk, side, sz in self._recent_fp_events:
            if cutoff is not None and ts < cutoff:
                continue
            row = fp.get(tk)
            if row is None:
                row = [0.0, 0.0]
                fp[tk] = row
            if side == "buy":
                row[0] += sz
            elif side == "sell":
                row[1] += sz
        return {tk: (v[0], v[1]) for tk, v in fp.items()}

    def get_profile_payload(self) -> Dict[str, Any]:
        poc, vah, val = self.recompute_value_area()
        vwap_info = self.compute_vwap()
        sorted_prof = [
            [self._to_price(t), round(v[0], 1), round(v[1], 1), round(v[2], 1)]
            for t, v in sorted(self.profile.items())
        ]
        # Flag unfinished business at HOD/LOD
        unfinished_high = False
        unfinished_low = False
        if self.hod > 0:
            ht = self._to_tick(self.hod)
            hp = self.profile.get(ht)
            if hp and hp[0] > 0 and hp[1] > 0:
                unfinished_high = True
        if self.lod > 0:
            lt = self._to_tick(self.lod)
            lp = self.profile.get(lt)
            if lp and lp[0] > 0 and lp[1] > 0:
                unfinished_low = True

        return {
            "total_volume": round(self.total_volume, 1),
            "cvd": round(self.cvd, 1),
            "poc": poc,
            "vah": vah,
            "val": val,
            "hod": round(self.hod, self.decimals) if self.hod > 0 else None,
            "lod": round(self.lod, self.decimals) if self.lod > 0 else None,
            "unfinished_high": unfinished_high,
            "unfinished_low": unfinished_low,
            **vwap_info,
            "levels": sorted_prof,
        }

    def get_backfill_payload(self, max_columns: int = 360, max_trades: int = 600) -> Dict[str, Any]:
        cols = list(self.heatmap_columns)[-max_columns:]
        trades = [t.to_dict() for t in list(self.recent_trades)[-max_trades:]]
        return {
            "symbol": self.spec.symbol,
            "min_tick": self.min_tick,
            "decimals": self.decimals,
            "columns": cols,
            "trades": trades,
            "profile": self.get_profile_payload(),
            "structural_levels": self.get_all_levels(),
            "zones": list(self.zones),
        }
