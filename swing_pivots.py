"""swing_pivots — Exact causal Python port of `pine/DCLadderKernelV7.pine` and `pine/SwingLab.pine`.

Implements the Directional-Change (DC) SwingPivots engine with full mathematical parity to
the Pine v6 kernel and SwingLab indicators:
  - Developing swing direction (+1 up / -1 down / 0 bootstrap idle)
  - Developing pivot high / low tracking (strict > / < extremes + body edge snapshot)
  - Confirmed pivot high / low detection (theta * ATR reversal + eqTol structural confirmation
    bar + measured child-bar or body-heuristic intrabar ordering on outside bars)
  - Pivot structure tagging (H, L, HH, HL, LH, LL, EQH, EQL)
  - Multi-tier PivotBook ring buffers & cumulative theta/span ladder builders
  - SidewaysBook contracting inside-bar runs (with eqTol tolerance and pivot-confirmation cut)
    plus SwingLab enclosing trendline fitting and geometric shape classification
  - SwingLab directional leg metrics (straightness, smoothness, acceleration, overlap,
    angle, streak, pullback, and BUILDING / EVEN / CLIMAX shape)
  - Timeframe-aware auto-theta, auto-TF ladder, and MTF child-bar timestamp alignment

Strict zero-lookahead causality: every bar step uses only bars 0..i (and optional sub-bars
strictly inside bar i).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Sequence

import numpy as np
import pandas as pd

# ── Kernel constants (DCLadderKernelV7.pine) ──────────────────────────────────
DIR_IDLE = 0
DIR_UP = 1
DIR_DOWN = -1

TAG_H = 0
TAG_L = 1
TAG_HH = 2
TAG_HL = 3
TAG_LH = 4
TAG_LL = 5
TAG_EQH = 6
TAG_EQL = 7
TAG_DEV = -1

_TAG_NAMES = {
    TAG_H: "H",
    TAG_L: "L",
    TAG_HH: "HH",
    TAG_HL: "HL",
    TAG_LH: "LH",
    TAG_LL: "LL",
    TAG_EQH: "EQH",
    TAG_EQL: "EQL",
    TAG_DEV: "DEV",
}

SW_FIT_CAP = 20


def tag_name(code: int) -> str:
    """Map integer pivot tag code to its string label."""
    return _TAG_NAMES.get(int(code), "?")


def bit_get(mask: int, tier: int) -> bool:
    """Return True iff bit `tier` is set in integer bitmask `mask`."""
    return tier >= 0 and bool((int(mask) >> int(tier)) & 1)


def chain(steps: Sequence[float]) -> list[float]:
    """Convert adjacent per-parent multipliers to cumulative-vs-tier-0 multipliers."""
    out = [1.0]
    acc = 1.0
    for s in steps:
        acc *= float(s)
        out.append(acc)
    return out


def chain_span(steps: Sequence[float]) -> list[int]:
    """Convert adjacent TF bar-span ratios to rounded integer cumulative span factors."""
    out = [1]
    acc = 1.0
    for s in steps:
        acc *= float(s)
        out.append(int(math.floor(acc + 0.5)) if acc >= 0 else int(round(acc)))
    return out


# ── Timeframe & auto-theta helpers (SwingLab.pine) ───────────────────────────
_TF_RE = re.compile(r"^\s*(\d*)\s*([a-zA-Z]*)\s*$")


def tf_to_seconds(tf: str) -> float:
    """Parse TradingView/Python timeframe string (e.g. '1', '15m', '4h', '1D', '1W', '1M') to seconds."""
    m = _TF_RE.match(str(tf))
    if not m:
        raise ValueError(f"Unrecognized timeframe: {tf!r}")
    num_s, unit = m.group(1), m.group(2).upper()
    num = int(num_s) if num_s else 1
    if unit in ("", "MIN", "M") and unit != "M":
        return float(num * 60)
    if unit == "" or unit == "MIN":
        return float(num * 60)
    if unit == "S":
        return float(num)
    if unit == "H":
        return float(num * 3600)
    if unit == "D":
        return float(num * 86400)
    if unit == "W":
        return float(num * 604800)
    if unit == "M":
        # Distinguish lowercase 'm' (minutes) vs uppercase 'M' (months) using original input.
        raw_unit = m.group(2)
        if raw_unit == "m" or raw_unit == "min":
            return float(num * 60)
        return float(num * 2592000)
    raise ValueError(f"Unsupported timeframe unit in {tf!r}")


def auto_theta(tf: str) -> float:
    """SwingLab / v11 timeframe-keyed reversal threshold (in ATR multiples)."""
    sec = tf_to_seconds(tf)
    if sec >= 2592000:
        return 1.4
    if sec >= 604800:
        return 1.3
    if sec >= 86400:
        return 1.2
    return 1.05


def auto_parent_tf(tf: str) -> str:
    """Verbatim port of SwingLab `f_autoTF` parent timeframe selector (~4-6x steps)."""
    m = tf_to_seconds(tf) / 60.0
    if m <= 1:
        return "5m"
    if m <= 2:
        return "10m"
    if m <= 3:
        return "15m"
    if m <= 5:
        return "30m"
    if m <= 15:
        return "1h"
    if m <= 30:
        return "2h"
    if m <= 60:
        return "4h"
    if m <= 120:
        return "8h"
    if m <= 240:
        return "1D"
    if m <= 720:
        return "2D"
    if m <= 2880:
        return "1W"
    if m <= 10080:
        return "1M"
    if m <= 43800:
        return "3M"
    if m <= 131400:
        return "6M"
    return "12M"


def auto_tf_ladder(tf: str, n_tiers: int = 4) -> list[str]:
    """Build deduplicated MTF ladder [T0, T1, ...] up to `n_tiers` (max 4, matching SwingLab)."""
    count = max(1, min(4, int(n_tiers)))
    ladder = [tf]
    while len(ladder) < count:
        nxt = auto_parent_tf(ladder[-1])
        if nxt == ladder[-1] or tf_to_seconds(nxt) <= tf_to_seconds(ladder[-1]):
            break
        ladder.append(nxt)
    return ladder


# ── Wilder ATR & Intrabar Ordering ───────────────────────────────────────────
def atr_wilder(
    high: Sequence[float] | np.ndarray,
    low: Sequence[float] | np.ndarray,
    close: Sequence[float] | np.ndarray,
    length: int = 14,
) -> np.ndarray:
    """Exact Pine `ta.atr(length)`: Wilder RMA of True Range, SMA-seeded at bar `length - 1`."""
    if length < 1:
        raise ValueError(f"atr length must be >= 1, got {length}")
    h = np.asarray(high, dtype=np.float64)
    l = np.asarray(low, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    n = len(c)
    out = np.full(n, np.nan, dtype=np.float64)
    if n == 0 or n < length:
        return out

    tr = np.empty(n, dtype=np.float64)
    tr[0] = h[0] - l[0]
    if n > 1:
        pc = c[:-1]
        tr[1:] = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - pc), np.abs(l[1:] - pc)))

    out[length - 1] = float(np.mean(tr[:length]))
    alpha = 1.0 / float(length)
    for i in range(length, n):
        out[i] = out[i - 1] + alpha * (tr[i] - out[i - 1])
    return out


def order_from_child(
    ch_high: Sequence[float] | np.ndarray,
    ch_low: Sequence[float] | np.ndarray,
) -> int:
    """Exact port of `DCLadderKernelV7.orderFromChild`.

    Returns:
      +1 if child high printed strictly before child low
      -1 if child low printed strictly before child high
       0 if empty, mismatched length, NaN present, or same child bar holds both extremes.
    """
    h = np.asarray(ch_high, dtype=np.float64)
    l = np.asarray(ch_low, dtype=np.float64)
    n = len(h)
    if n == 0 or len(l) != n:
        return 0
    if np.isnan(h).any() or np.isnan(l).any():
        return 0
    i_h = int(np.argmax(h))
    i_l = int(np.argmin(l))
    if i_h < i_l:
        return 1
    if i_h > i_l:
        return -1
    return 0


def _index_ns(index: pd.DatetimeIndex) -> np.ndarray:
    """Convert DatetimeIndex to int64 nanoseconds safely across pandas 2/3 storage units."""
    dt_idx = pd.DatetimeIndex(pd.to_datetime(index))
    return dt_idx.as_unit("ns").asi8


def _is_date_only_index(index: pd.DatetimeIndex) -> bool:
    if len(index) == 0:
        return False
    dt_idx = pd.DatetimeIndex(pd.to_datetime(index))
    return bool((dt_idx.hour == 0).all() and (dt_idx.minute == 0).all() and (dt_idx.second == 0).all())


def compute_intrabar_order(parent_df: pd.DataFrame, child_df: pd.DataFrame) -> np.ndarray:
    """Compute per-parent-bar measured intrabar order (+1/-1/0) from a finer child OHLCV frame."""
    n = len(parent_df)
    out = np.zeros(n, dtype=np.int8)
    if n == 0 or child_df is None or len(child_df) == 0:
        return out

    ch_h = child_df["high"].to_numpy(dtype=np.float64)
    ch_l = child_df["low"].to_numpy(dtype=np.float64)
    ch_ns = _index_ns(child_df.index)

    p_idx = pd.DatetimeIndex(pd.to_datetime(parent_df.index))
    if _is_date_only_index(p_idx):
        day_starts = _index_ns(p_idx.normalize())
        day_ends = _index_ns((p_idx + pd.Timedelta(days=1)).normalize())
        lo_pos = np.searchsorted(ch_ns, day_starts, side="left")
        hi_pos = np.searchsorted(ch_ns, day_ends, side="left")
    else:
        p_ns = _index_ns(p_idx)
        lo_pos = np.searchsorted(ch_ns, p_ns, side="left")
        hi_pos = np.empty(n, dtype=np.int64)
        if n > 1:
            hi_pos[:-1] = lo_pos[1:]
        hi_pos[-1] = len(ch_ns)

    for i in range(n):
        a, b = int(lo_pos[i]), int(hi_pos[i])
        if b > a:
            out[i] = order_from_child(ch_h[a:b], ch_l[a:b])
    return out


def resolve_hi_first(direction: int, open_: float, close_: float, known: int = 0) -> bool:
    """Exact port of `DCLadderKernelV7.f_hiFirst(d, known)`."""
    if known == 1:
        return True
    if known == -1:
        return False
    if close_ < open_:
        return True
    if close_ > open_:
        return False
    return direction == DIR_DOWN


# ── Streaming Kernel State Books (DCLadderKernelV7.pine) ─────────────────────
class PivotBook:
    """Multi-tier Directional-Change pivot state machine matching `DCLadderKernelV7.PivotBook`."""

    def __init__(self, n_tiers: int = 1, cap_per_tier: int | None = None) -> None:
        self.n_tiers = max(1, min(6, int(n_tiers)))
        self.cap: int | None = None if cap_per_tier is None else max(8, int(cap_per_tier))

        self.dir: list[int] = [DIR_IDLE] * self.n_tiers
        self.ext_p: list[float] = [math.nan] * self.n_tiers
        self.ext_b: list[int | None] = [None] * self.n_tiers
        self.ext_body: list[float] = [math.nan] * self.n_tiers

        self.up_e: list[float] = [math.nan] * self.n_tiers
        self.up_b: list[int | None] = [None] * self.n_tiers
        self.up_body: list[float] = [math.nan] * self.n_tiers

        self.dn_e: list[float] = [math.nan] * self.n_tiers
        self.dn_b: list[int | None] = [None] * self.n_tiers
        self.dn_body: list[float] = [math.nan] * self.n_tiers

        self.cnt: list[int] = [0] * self.n_tiers
        self._records: list[list[tuple[float, int, int, bool, int, float]]] = [
            [] for _ in range(self.n_tiers)
        ]

    def _push(
        self,
        tier: int,
        pp: float,
        pb_bar: int,
        conf_bar: int,
        is_hi: bool,
        body: float,
        eq_tol: float,
    ) -> None:
        c = self.cnt[tier]
        prev_rec = self.pivot_at(tier, 1) if c >= 2 else None
        prev_same = prev_rec[0] if prev_rec is not None else math.nan

        if is_hi:
            if math.isnan(prev_same):
                tg = TAG_H
            elif pp > prev_same + eq_tol:
                tg = TAG_HH
            elif pp < prev_same - eq_tol:
                tg = TAG_LH
            else:
                tg = TAG_EQH
        else:
            if math.isnan(prev_same):
                tg = TAG_L
            elif pp < prev_same - eq_tol:
                tg = TAG_LL
            elif pp > prev_same + eq_tol:
                tg = TAG_HL
            else:
                tg = TAG_EQL

        rec = (float(pp), int(pb_bar), int(conf_bar), bool(is_hi), int(tg), float(body))
        buf = self._records[tier]
        if self.cap is None:
            buf.append(rec)
        else:
            w = c % self.cap
            if len(buf) < self.cap:
                buf.append(rec)
            else:
                buf[w] = rec
        self.cnt[tier] = c + 1

    def pivot_tick(
        self,
        bar_index: int,
        open_: float,
        high: float,
        low: float,
        close: float,
        prev_high: float | None,
        prev_low: float | None,
        theta0_atr: float,
        atr: float,
        eq_tol: float,
        struct_confirm: bool = True,
        intrabar: bool = True,
        tier_mul: Sequence[float] | None = None,
        hi_first: int = 0,
    ) -> tuple[int, int]:
        """Advance all tiers by one bar. Returns `(conf_mask, dev_mask)`."""
        conf_mask = 0
        dev_mask = 0
        if atr is None or math.isnan(atr) or atr <= 0.0:
            return conf_mask, dev_mask
        if math.isnan(open_) or math.isnan(high) or math.isnan(low) or math.isnan(close):
            return conf_mask, dev_mask

        up_src = high if intrabar else close
        dn_src = low if intrabar else close
        has_prev_h = prev_high is not None and not math.isnan(prev_high)
        has_prev_l = prev_low is not None and not math.isnan(prev_low)
        hh1 = has_prev_h and (high > prev_high + eq_tol)
        ll1 = has_prev_l and (low < prev_low - eq_tol)
        gate = bool(struct_confirm)
        body_hi = max(open_, close)
        body_lo = min(open_, close)

        mul_seq = list(tier_mul) if tier_mul is not None else [1.0]
        mul_sz = len(mul_seq)

        for t in range(self.n_tiers):
            mul = 1.0 if mul_sz == 0 else float(mul_seq[t if t < mul_sz else mul_sz - 1])
            th = theta0_atr * atr * mul
            t_bit = 1 << t
            d = self.dir[t]

            if d == DIR_IDLE:
                if math.isnan(self.up_e[t]) or high > self.up_e[t]:
                    self.up_e[t] = high
                    self.up_b[t] = bar_index
                    self.up_body[t] = body_hi
                if math.isnan(self.dn_e[t]) or low < self.dn_e[t]:
                    self.dn_e[t] = low
                    self.dn_b[t] = bar_index
                    self.dn_body[t] = body_lo

                if self.up_e[t] - dn_src >= th and (not gate or ll1):
                    self._push(t, self.up_e[t], int(self.up_b[t]), bar_index, True, self.up_body[t], eq_tol)
                    conf_mask |= t_bit
                    self.dir[t] = DIR_DOWN
                    self.ext_p[t] = low
                    self.ext_b[t] = bar_index
                    self.ext_body[t] = body_lo
                elif up_src - self.dn_e[t] >= th and (not gate or hh1):
                    self._push(t, self.dn_e[t], int(self.dn_b[t]), bar_index, False, self.dn_body[t], eq_tol)
                    conf_mask |= t_bit
                    self.dir[t] = DIR_UP
                    self.ext_p[t] = high
                    self.ext_b[t] = bar_index
                    self.ext_body[t] = body_hi

            elif d == DIR_UP:
                new_high = high > self.ext_p[t]
                if new_high:
                    self.ext_p[t] = high
                    self.ext_b[t] = bar_index
                    self.ext_body[t] = body_hi
                    dev_mask |= t_bit
                elif self.ext_b[t] == bar_index:
                    self.ext_body[t] = body_hi

                order_ok = (not gate) or (resolve_hi_first(DIR_UP, open_, close, hi_first) if new_high else True)
                if (not gate or ll1) and order_ok and (self.ext_p[t] - dn_src >= th):
                    self._push(t, self.ext_p[t], int(self.ext_b[t]), bar_index, True, self.ext_body[t], eq_tol)
                    conf_mask |= t_bit
                    self.dir[t] = DIR_DOWN
                    self.ext_p[t] = low
                    self.ext_b[t] = bar_index
                    self.ext_body[t] = body_lo

            else:  # d == DIR_DOWN
                new_low = low < self.ext_p[t]
                if new_low:
                    self.ext_p[t] = low
                    self.ext_b[t] = bar_index
                    self.ext_body[t] = body_lo
                    dev_mask |= t_bit
                elif self.ext_b[t] == bar_index:
                    self.ext_body[t] = body_lo

                order_ok2 = (not gate) or ((not resolve_hi_first(DIR_DOWN, open_, close, hi_first)) if new_low else True)
                if (not gate or hh1) and order_ok2 and (up_src - self.ext_p[t] >= th):
                    self._push(t, self.ext_p[t], int(self.ext_b[t]), bar_index, False, self.ext_body[t], eq_tol)
                    conf_mask |= t_bit
                    self.dir[t] = DIR_UP
                    self.ext_p[t] = high
                    self.ext_b[t] = bar_index
                    self.ext_body[t] = body_hi

        return conf_mask, dev_mask

    def dev_pivot(self, tier: int = 0) -> tuple[int, float, int | None, float]:
        """Return `(dir, ext_p, ext_b, ext_body)` for `tier`."""
        return self.dir[tier], self.ext_p[tier], self.ext_b[tier], self.ext_body[tier]

    def pivot_at(self, tier: int = 0, back: int = 0) -> tuple[float, int, int, bool, int, float] | None:
        """Return `(price, bar, conf_bar, is_hi, tag_code, body)` `back` steps from newest, or None."""
        c = self.cnt[tier]
        avail = c if self.cap is None else min(c, self.cap)
        if back < 0 or back >= avail:
            return None
        pos = c - 1 - back
        idx = pos if self.cap is None else (pos % self.cap)
        return self._records[tier][idx]

    def copy_recent(
        self,
        tier: int = 0,
        n: int = 64,
        include_dev: bool = False,
    ) -> list[tuple[float, int, int | None, bool, int, float]]:
        """Return up to `n` confirmed pivots oldest-first, optionally appending the developing pivot."""
        c = self.cnt[tier]
        avail = min(c, n) if self.cap is None else min(c, min(n, self.cap))
        out: list[tuple[float, int, int | None, bool, int, float]] = []
        for j in range(avail):
            rec = self.pivot_at(tier, avail - 1 - j)
            if rec is not None:
                out.append(rec)
        if include_dev and self.dir[tier] != DIR_IDLE and self.ext_b[tier] is not None:
            out.append(
                (
                    float(self.ext_p[tier]),
                    int(self.ext_b[tier]),
                    None,
                    self.dir[tier] == DIR_UP,
                    TAG_DEV,
                    float(self.ext_body[tier]),
                )
            )
        return out


class SidewaysBook:
    """Contracting inside-bar run tracker matching `DCLadderKernelV7.SidewaysBook`."""

    def __init__(self, n_tiers: int = 1, cap_per_tier: int | None = None) -> None:
        self.n_tiers = max(1, min(6, int(n_tiers)))
        self.cap: int | None = None if cap_per_tier is None else max(8, int(cap_per_tier))

        self.cur_b0: list[int | None] = [None] * self.n_tiers
        self.cur_len: list[int] = [0] * self.n_tiers
        self.cur_hi: list[float] = [math.nan] * self.n_tiers
        self.cur_lo: list[float] = [math.nan] * self.n_tiers

        self.cnt: list[int] = [0] * self.n_tiers
        self._runs: list[list[tuple[int, int, float, float, int]]] = [
            [] for _ in range(self.n_tiers)
        ]

    def _close_run(self, tier: int, min_bars: int) -> bool:
        length = self.cur_len[tier]
        kept = False
        if length > 0 and length >= min_bars and self.cur_b0[tier] is not None:
            b0 = int(self.cur_b0[tier])
            b1 = b0 + length - 1
            rec = (b0, b1, float(self.cur_hi[tier]), float(self.cur_lo[tier]), int(length))
            c = self.cnt[tier]
            buf = self._runs[tier]
            if self.cap is None:
                buf.append(rec)
            else:
                w = c % self.cap
                if len(buf) < self.cap:
                    buf.append(rec)
                else:
                    buf[w] = rec
            self.cnt[tier] = c + 1
            kept = True
        self.cur_b0[tier] = None
        self.cur_len[tier] = 0
        self.cur_hi[tier] = math.nan
        self.cur_lo[tier] = math.nan
        return kept

    def sideways_tick(
        self,
        bar_index: int,
        high: float,
        low: float,
        prev_high: float | None,
        prev_low: float | None,
        min_bars: int,
        eq_tol: float,
        conf_mask: int,
    ) -> tuple[int, int]:
        """Advance all tiers by one bar after `pivot_tick`. Returns `(open_mask, close_mask)`."""
        open_mask = 0
        close_mask = 0
        inside = (
            prev_high is not None
            and prev_low is not None
            and not math.isnan(prev_high)
            and not math.isnan(prev_low)
            and high <= prev_high + eq_tol
            and low >= prev_low - eq_tol
        )
        mb = max(1, int(min_bars))

        for t in range(self.n_tiers):
            t_bit = 1 << t
            pivot_here = bit_get(conf_mask, t)
            if pivot_here and self.cur_len[t] > 0:
                if self._close_run(t, mb):
                    close_mask |= t_bit

            if inside and self.cur_len[t] == 0:
                self.cur_b0[t] = bar_index
                self.cur_len[t] = 1
                self.cur_hi[t] = high
                self.cur_lo[t] = low
                open_mask |= t_bit

            if inside and self.cur_len[t] > 0 and self.cur_b0[t] != bar_index:
                self.cur_len[t] += 1
                self.cur_hi[t] = max(self.cur_hi[t], high)
                self.cur_lo[t] = min(self.cur_lo[t], low)

            if (not inside) and self.cur_len[t] > 0:
                if self._close_run(t, mb):
                    close_mask |= t_bit

        return open_mask, close_mask

    def sideways_at(self, tier: int = 0, back: int = 0) -> tuple[int, int, float, float, int] | None:
        """Return `(first_bar, last_bar, high, low, bars)` `back` steps from newest, or None."""
        c = self.cnt[tier]
        avail = c if self.cap is None else min(c, self.cap)
        if back < 0 or back >= avail:
            return None
        pos = c - 1 - back
        idx = pos if self.cap is None else (pos % self.cap)
        return self._runs[tier][idx]

    def sideways_live(self, tier: int = 0) -> tuple[int | None, int, float, float]:
        """Return open run `(first_bar, bars, high, low)`. `bars == 0` means idle."""
        return self.cur_b0[tier], self.cur_len[tier], self.cur_hi[tier], self.cur_lo[tier]


# ── SwingLab Metrics & Sideways Geometry (SwingLab.pine) ─────────────────────
def fit_edge(
    high: Sequence[float] | np.ndarray,
    low: Sequence[float] | np.ndarray,
    b_last: int,
    n: int,
    upper: bool,
    atr_val: float,
) -> tuple[float, float]:
    """Exact port of SwingLab `f_fitEdge(bLast, n, upper, atr)`."""
    if n <= 0 or b_last < 0 or b_last - (n - 1) < 0:
        return math.nan, math.nan
    src = high if upper else low
    if n == 1:
        v = float(src[b_last])
        return v, v

    start = b_last - (n - 1)
    eps = (0.0 if (atr_val is None or math.isnan(atr_val)) else float(atr_val)) * 1e-6
    best: float | None = None
    y0 = math.nan
    y1 = math.nan

    for a in range(n - 1):
        ya = float(src[start + a])
        for b in range(a + 1, n):
            yb = float(src[start + b])
            m = (yb - ya) / (b - a)
            c = ya - m * a
            ok = True
            cost = 0.0
            for k in range(n):
                yk = float(src[start + k])
                gap = (m * k + c) - yk if upper else yk - (m * k + c)
                if gap < -eps:
                    ok = False
                cost += gap
            if ok and (best is None or cost < best):
                best = cost
                y0 = c
                y1 = m * (n - 1) + c
    return y0, y1


def classify_sideways_shape(t_y0: float, t_y1: float, b_y0: float, b_y1: float) -> str:
    """Exact port of SwingLab `f_swShape(tY0, tY1, bY0, bY1)`."""
    if any(math.isnan(v) for v in (t_y0, t_y1, b_y0, b_y1)):
        return ""
    rise_t = t_y1 - t_y0
    rise_b = b_y1 - b_y0
    w0 = t_y0 - b_y0
    w1 = t_y1 - b_y1
    cut = max((w0 + w1) * 0.05, 1e-9)
    t_up = rise_t > cut
    t_dn = rise_t < -cut
    b_up = rise_b > cut
    b_dn = rise_b < -cut
    conv = w0 > 0 and w1 < w0 * 0.8
    divg = w0 > 0 and w1 > w0 * 1.25

    if not t_up and not t_dn and b_up:
        return "ASC TRI"
    if not t_up and not t_dn and b_dn:
        return "BROAD ↓"
    if not b_up and not b_dn and t_dn:
        return "DESC TRI"
    if not b_up and not b_dn and t_up:
        return "BROAD ↑"
    if t_dn and b_up:
        return "SYM TRI"
    if t_up and b_dn:
        return "MEGAPHONE"
    if t_up and b_up:
        return "RISE WEDGE" if conv else "RISE BROAD" if divg else "RISE CHAN"
    if t_dn and b_dn:
        return "FALL WEDGE" if conv else "FALL BROAD" if divg else "FALL CHAN"
    return "RECT"


def classify_leg_shape(accel: float | None, build_thresh: float = 0.05) -> str:
    """Exact port of SwingLab `f_shape(accel)`."""
    if accel is None or math.isnan(accel):
        return "—"
    if accel > build_thresh:
        return "BUILDING"
    if accel < -build_thresh:
        return "CLIMAX"
    return "EVEN"


def _compute_leg_metrics(
    cls: np.ndarray,
    cabs: np.ndarray,
    cflp: np.ndarray,
    covl: np.ndarray,
    w: int,
    atr_val: float,
    i_end: int,
    p_start: float,
    p_end: float,
    direction: int,
    angle_ref: float = 1.0,
) -> tuple[float, float, float, float, float]:
    """Exact port of SwingLab `f_metrics`."""
    straight = math.nan
    smooth = math.nan
    accel = math.nan
    overlap = math.nan
    angle = math.nan

    n = len(cls)
    i0 = i_end - w
    height = math.nan if (math.isnan(p_start) or math.isnan(p_end)) else abs(p_end - p_start)
    if i0 >= 0 and i_end < n and w >= 1 and not math.isnan(atr_val) and atr_val > 0.0:
        gross = float(cabs[i_end] - cabs[i0])
        if not math.isnan(p_start):
            gross += abs(float(cls[i0]) - p_start)
        if not math.isnan(p_end):
            gross += abs(p_end - float(cls[i_end]))
        if gross > 0.0 and not math.isnan(height):
            straight = height / gross
        if w >= 3:
            flips = int(cflp[i_end] - cflp[i0 + 1])
            smooth = 1.0 - (1.0 * flips / (w - 1))
        ov = float(covl[i_end] - covl[i0])
        overlap = ov / w
        half = w // 2
        if w >= 3 and half >= 1:
            i_mid = i_end - (w - half)
            dc1 = float(cls[i_mid] - cls[i0])
            dc2 = float(cls[i_end] - cls[i_mid])
            rate1 = dc1 / (half * atr_val)
            rate2 = dc2 / ((w - half) * atr_val)
            accel = direction * (rate2 - rate1)
        if not math.isnan(height):
            height_atr = height / atr_val
            angle = math.degrees(math.atan((height_atr / w) / angle_ref))
    return straight, smooth, accel, overlap, angle


def _compute_streak(cls: np.ndarray, w: int, i_end: int, streak_cap: int = 300) -> int:
    """Exact port of SwingLab `f_streak(w, endOff)`."""
    lim = min(w, streak_cap)
    best = 0
    cur = 0
    prev_sgn = 0
    if lim >= 1:
        for i in range(lim - 1, -1, -1):
            idx = i_end - i
            if idx <= 0:
                sgn = 0
            else:
                sgn = 1 if cls[idx] > cls[idx - 1] else (-1 if cls[idx] < cls[idx - 1] else 0)
            cur = 0 if sgn == 0 else (cur + 1 if sgn == prev_sgn else 1)
            if cur > best:
                best = cur
            prev_sgn = sgn
    return best


# ── Output Dataclasses & Result Container ────────────────────────────────────
@dataclass(frozen=True)
class ConfirmedPivot:
    bar: int
    conf_bar: int
    price: float
    is_high: bool
    tag: str
    tag_code: int
    body: float
    time: Any = None
    conf_time: Any = None

    @property
    def kind(self) -> str:
        return "H" if self.is_high else "L"

    @property
    def lag(self) -> int:
        return self.conf_bar - self.bar


@dataclass(frozen=True)
class DevelopingPivot:
    direction: int  # +1 tracking high (upswing), -1 tracking low (downswing), 0 idle
    price: float
    bar: int | None
    body: float
    as_of_bar: int
    time: Any = None
    tag: str = "DEV"
    tag_code: int = TAG_DEV

    @property
    def is_high(self) -> bool | None:
        if self.direction == DIR_UP:
            return True
        if self.direction == DIR_DOWN:
            return False
        return None

    @property
    def swing_direction(self) -> str:
        if self.direction == DIR_UP:
            return "up"
        if self.direction == DIR_DOWN:
            return "down"
        return "idle"

    @property
    def bars_since_extreme(self) -> int | None:
        if self.bar is None:
            return None
        return self.as_of_bar - self.bar


@dataclass(frozen=True)
class SwingLeg:
    start_bar: int
    end_bar: int
    start_price: float
    end_price: float
    direction: int  # +1 up-leg, -1 down-leg
    is_developing: bool
    conf_bar: int | None
    bars: int
    height: float
    height_pct: float
    height_atr: float
    straight: float
    smooth: float
    accel: float
    overlap: float
    angle: float
    streak: int
    pullback: float
    shape: str
    start_time: Any = None
    end_time: Any = None


@dataclass(frozen=True)
class SidewaysSwing:
    start_bar: int
    end_bar: int
    bars: int
    high: float
    low: float
    is_live: bool
    top_y0: float = math.nan
    top_y1: float = math.nan
    bot_y0: float = math.nan
    bot_y1: float = math.nan
    shape: str = ""
    start_time: Any = None
    end_time: Any = None


@dataclass
class SwingPivotsResult:
    n: int
    index: pd.Index
    theta: float
    tf: str
    atr: np.ndarray
    eq_tol: np.ndarray
    hi_first_used: np.ndarray
    confirmed_pivots: list[ConfirmedPivot]
    confirmed_swings: list[SwingLeg]
    developing_swing: SwingLeg | None
    sideways_swings: list[SidewaysSwing]
    live_sideways_swing: SidewaysSwing | None
    dev_swing_dir: np.ndarray
    dev_pivot_price: np.ndarray
    dev_pivot_bar: np.ndarray
    dev_pivot_body: np.ndarray
    dev_extended: np.ndarray
    pivot_confirmed: np.ndarray
    confirmed_pivot_idx: np.ndarray
    last_confirmed_idx: np.ndarray

    @property
    def confirmed_highs(self) -> list[ConfirmedPivot]:
        return [p for p in self.confirmed_pivots if p.is_high]

    @property
    def confirmed_lows(self) -> list[ConfirmedPivot]:
        return [p for p in self.confirmed_pivots if not p.is_high]

    @property
    def developing_pivot(self) -> DevelopingPivot:
        if self.n == 0:
            return DevelopingPivot(DIR_IDLE, math.nan, None, math.nan, -1, None)
        return self.developing_pivot_at(self.n - 1)

    def developing_pivot_at(self, bar_idx: int) -> DevelopingPivot:
        """Return the causal DevelopingPivot state as of `bar_idx`."""
        if bar_idx < 0 or bar_idx >= self.n:
            raise IndexError(f"bar_idx {bar_idx} out of range [0, {self.n})")
        d = int(self.dev_swing_dir[bar_idx])
        eb = int(self.dev_pivot_bar[bar_idx])
        bar = eb if eb >= 0 else None
        t = self.index[bar] if bar is not None else None
        return DevelopingPivot(
            direction=d,
            price=float(self.dev_pivot_price[bar_idx]),
            bar=bar,
            body=float(self.dev_pivot_body[bar_idx]),
            as_of_bar=bar_idx,
            time=t,
        )

    def pivots_df(self, include_developing: bool = False) -> pd.DataFrame:
        """DataFrame of confirmed pivots (and optionally the live developing pivot)."""
        rows = [
            {
                "bar": p.bar,
                "time": p.time,
                "conf_bar": p.conf_bar,
                "conf_time": p.conf_time,
                "price": p.price,
                "is_high": p.is_high,
                "kind": p.kind,
                "tag": p.tag,
                "tag_code": p.tag_code,
                "body": p.body,
                "lag": p.lag,
                "is_developing": False,
            }
            for p in self.confirmed_pivots
        ]
        if include_developing:
            dev = self.developing_pivot
            if dev.direction != DIR_IDLE and dev.bar is not None:
                rows.append(
                    {
                        "bar": dev.bar,
                        "time": dev.time,
                        "conf_bar": None,
                        "conf_time": None,
                        "price": dev.price,
                        "is_high": dev.is_high,
                        "kind": "H" if dev.is_high else "L",
                        "tag": dev.tag,
                        "tag_code": dev.tag_code,
                        "body": dev.body,
                        "lag": None,
                        "is_developing": True,
                    }
                )
        return pd.DataFrame(rows)

    def swings_df(self, include_developing: bool = True) -> pd.DataFrame:
        """DataFrame of directional swings and SwingLab metrics."""
        legs = list(self.confirmed_swings)
        if include_developing and self.developing_swing is not None:
            legs.append(self.developing_swing)
        rows = [
            {
                "start_bar": s.start_bar,
                "end_bar": s.end_bar,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "start_price": s.start_price,
                "end_price": s.end_price,
                "direction": s.direction,
                "is_developing": s.is_developing,
                "conf_bar": s.conf_bar,
                "bars": s.bars,
                "height": s.height,
                "height_pct": s.height_pct,
                "height_atr": s.height_atr,
                "straight": s.straight,
                "smooth": s.smooth,
                "accel": s.accel,
                "overlap": s.overlap,
                "angle": s.angle,
                "streak": s.streak,
                "pullback": s.pullback,
                "shape": s.shape,
            }
            for s in legs
        ]
        return pd.DataFrame(rows)

    def state_df(self) -> pd.DataFrame:
        """Per-bar causal developing swing/pivot and confirmation series."""
        return pd.DataFrame(
            {
                "atr": self.atr,
                "eq_tol": self.eq_tol,
                "hi_first_used": self.hi_first_used,
                "dev_swing_dir": self.dev_swing_dir,
                "dev_pivot_price": self.dev_pivot_price,
                "dev_pivot_bar": self.dev_pivot_bar,
                "dev_pivot_body": self.dev_pivot_body,
                "dev_extended": self.dev_extended,
                "pivot_confirmed": self.pivot_confirmed,
                "confirmed_pivot_idx": self.confirmed_pivot_idx,
                "last_confirmed_idx": self.last_confirmed_idx,
            },
            index=self.index,
        )


# ── Main SwingPivots Detector ────────────────────────────────────────────────
class SwingPivots:
    """Directional-Change SwingPivots detector matching `DCLadderKernelV7.pine` + `SwingLab.pine`."""

    def __init__(
        self,
        theta: float | None = None,
        tf: str = "1D",
        atr_length: int = 14,
        eq_tol_atr: float = 0.1,
        eq_tol: float | np.ndarray | None = None,
        struct_confirm: bool = True,
        intrabar: bool = True,
        sw_min_bars: int = 1,
        angle_ref: float = 1.0,
        build_thresh: float = 0.05,
        streak_cap: int = 300,
    ) -> None:
        self.tf = str(tf)
        self.theta = float(auto_theta(self.tf) if theta is None else theta)
        self.atr_length = int(atr_length)
        self.eq_tol_atr = float(eq_tol_atr)
        self.eq_tol = eq_tol
        self.struct_confirm = bool(struct_confirm)
        self.intrabar = bool(intrabar)
        self.sw_min_bars = max(1, int(sw_min_bars))
        self.angle_ref = float(angle_ref)
        self.build_thresh = float(build_thresh)
        self.streak_cap = max(1, int(streak_cap))

    def _resolve_eq_tol(self, atr: np.ndarray) -> np.ndarray:
        n = len(atr)
        if self.eq_tol is None:
            out = np.where(np.isnan(atr), 0.0, atr) * self.eq_tol_atr
            return out.astype(np.float64)
        if np.ndim(self.eq_tol) == 0:
            return np.full(n, float(self.eq_tol), dtype=np.float64)
        arr = np.asarray(self.eq_tol, dtype=np.float64)
        if len(arr) != n:
            raise ValueError(f"eq_tol array length {len(arr)} != frame length {n}")
        return arr

    def detect(
        self,
        df: pd.DataFrame,
        child_df: pd.DataFrame | None = None,
        hi_first: Sequence[int] | np.ndarray | None = None,
    ) -> SwingPivotsResult:
        """Run causal SwingPivots + SwingLab detection over an OHLC(V) DataFrame."""
        if df is None or len(df) == 0:
            empty_idx = pd.Index([]) if df is None else df.index
            return SwingPivotsResult(
                n=0,
                index=empty_idx,
                theta=self.theta,
                tf=self.tf,
                atr=np.array([], dtype=np.float64),
                eq_tol=np.array([], dtype=np.float64),
                hi_first_used=np.array([], dtype=np.int8),
                confirmed_pivots=[],
                confirmed_swings=[],
                developing_swing=None,
                sideways_swings=[],
                live_sideways_swing=None,
                dev_swing_dir=np.array([], dtype=np.int8),
                dev_pivot_price=np.array([], dtype=np.float64),
                dev_pivot_bar=np.array([], dtype=np.int64),
                dev_pivot_body=np.array([], dtype=np.float64),
                dev_extended=np.array([], dtype=bool),
                pivot_confirmed=np.array([], dtype=np.int8),
                confirmed_pivot_idx=np.array([], dtype=np.int64),
                last_confirmed_idx=np.array([], dtype=np.int64),
            )

        o = df["open"].to_numpy(dtype=np.float64)
        h = df["high"].to_numpy(dtype=np.float64)
        l = df["low"].to_numpy(dtype=np.float64)
        c = df["close"].to_numpy(dtype=np.float64)
        n = len(df)
        idx = df.index

        atr = atr_wilder(h, l, c, length=self.atr_length)
        eq_tol_arr = self._resolve_eq_tol(atr)

        if hi_first is not None:
            ord_arr = np.asarray(hi_first, dtype=np.int8)
            if len(ord_arr) != n:
                raise ValueError(f"hi_first length {len(ord_arr)} != frame length {n}")
        elif child_df is not None:
            ord_arr = compute_intrabar_order(df, child_df)
        else:
            ord_arr = np.zeros(n, dtype=np.int8)

        pb = PivotBook(n_tiers=1, cap_per_tier=None)
        swb = SidewaysBook(n_tiers=1, cap_per_tier=None)

        dev_swing_dir = np.zeros(n, dtype=np.int8)
        dev_pivot_price = np.full(n, math.nan, dtype=np.float64)
        dev_pivot_bar = np.full(n, -1, dtype=np.int64)
        dev_pivot_body = np.full(n, math.nan, dtype=np.float64)
        dev_extended = np.zeros(n, dtype=bool)
        pivot_confirmed = np.zeros(n, dtype=np.int8)
        confirmed_pivot_idx = np.full(n, -1, dtype=np.int64)
        last_confirmed_idx = np.full(n, -1, dtype=np.int64)

        # SwingLab cumulative series for leg metrics
        cabs = np.zeros(n, dtype=np.float64)
        cflp = np.zeros(n, dtype=np.int64)
        covl = np.zeros(n, dtype=np.float64)
        last_sgn = 0

        confirmed_pivots: list[ConfirmedPivot] = []
        confirmed_swings: list[SwingLeg] = []
        sideways_swings: list[SidewaysSwing] = []

        sw_p = math.nan
        sw_b: int | None = None
        sw_prev_p = math.nan

        for i in range(n):
            prev_h = h[i - 1] if i > 0 else None
            prev_l = l[i - 1] if i > 0 else None
            eq_t = float(eq_tol_arr[i])
            atr_v = float(atr[i])

            # Ring maintenance (SwingLab.pine lines 325-340): updated every bar before f_metrics
            if i > 0:
                prev_c = c[i - 1]
                sgn = 1 if c[i] > prev_c else (-1 if c[i] < prev_c else 0)
                flip = 1 if (sgn != 0 and last_sgn != 0 and sgn != last_sgn) else 0
                if sgn != 0:
                    last_sgn = sgn
                rng1 = h[i - 1] - l[i - 1]
                ov = max(0.0, min(h[i], h[i - 1]) - max(l[i], l[i - 1])) / rng1 if rng1 > 0.0 else 0.0
                cabs[i] = cabs[i - 1] + abs(c[i] - prev_c)
                cflp[i] = cflp[i - 1] + flip
                covl[i] = covl[i - 1] + ov

            conf_mask, dev_mask = pb.pivot_tick(
                bar_index=i,
                open_=float(o[i]),
                high=float(h[i]),
                low=float(l[i]),
                close=float(c[i]),
                prev_high=float(prev_h) if prev_h is not None else None,
                prev_low=float(prev_l) if prev_l is not None else None,
                theta0_atr=self.theta,
                atr=atr_v,
                eq_tol=eq_t,
                struct_confirm=self.struct_confirm,
                intrabar=self.intrabar,
                tier_mul=(1.0,),
                hi_first=int(ord_arr[i]),
            )
            _sw_open, sw_close = swb.sideways_tick(
                bar_index=i,
                high=float(h[i]),
                low=float(l[i]),
                prev_high=float(prev_h) if prev_h is not None else None,
                prev_low=float(prev_l) if prev_l is not None else None,
                min_bars=self.sw_min_bars,
                eq_tol=eq_t,
                conf_mask=conf_mask,
            )

            if bit_get(sw_close, 0):
                rec_sw = swb.sideways_at(0, 0)
                if rec_sw is not None:
                    sb0, sb1, shi, slo, sbars = rec_sw
                    n_fit = min(sbars, SW_FIT_CAP)
                    top_y0, top_y1 = fit_edge(h, l, sb1, n_fit, True, atr_v)
                    bot_y0, bot_y1 = fit_edge(h, l, sb1, n_fit, False, atr_v)
                    sideways_swings.append(
                        SidewaysSwing(
                            start_bar=sb0,
                            end_bar=sb1,
                            bars=sbars,
                            high=shi,
                            low=slo,
                            is_live=False,
                            top_y0=top_y0,
                            top_y1=top_y1,
                            bot_y0=bot_y0,
                            bot_y1=bot_y1,
                            shape=classify_sideways_shape(top_y0, top_y1, bot_y0, bot_y1),
                            start_time=idx[sb0],
                            end_time=idx[sb1],
                        )
                    )

            if bit_get(conf_mask, 0):
                m0 = pb.pivot_at(0, 0)
                if m0 is not None:
                    p0, b0, cb0, hi0, tg0, bd0 = m0
                    piv_idx_new = len(confirmed_pivots)
                    confirmed_pivots.append(
                        ConfirmedPivot(
                            bar=b0,
                            conf_bar=cb0,
                            price=p0,
                            is_high=hi0,
                            tag=tag_name(tg0),
                            tag_code=tg0,
                            body=bd0,
                            time=idx[b0],
                            conf_time=idx[cb0],
                        )
                    )
                    pivot_confirmed[i] = 1 if hi0 else -1
                    confirmed_pivot_idx[i] = piv_idx_new

                    if sw_b is not None and not math.isnan(sw_p) and b0 > sw_b:
                        w = b0 - sw_b
                        bars_n = w + 1
                        direction = DIR_UP if hi0 else DIR_DOWN
                        height = abs(p0 - sw_p)
                        height_pct = (height / sw_p * 100.0) if sw_p > 0.0 else math.nan
                        height_atr = (height / atr_v) if (not math.isnan(atr_v) and atr_v > 0.0) else math.nan
                        straight, smooth, accel, overlap, angle = _compute_leg_metrics(
                            c, cabs, cflp, covl, w, atr_v, b0, sw_p, p0, direction, self.angle_ref
                        )
                        streak = _compute_streak(c, w, b0, self.streak_cap)
                        prior_leg = math.nan if math.isnan(sw_prev_p) else abs(sw_p - sw_prev_p)
                        pullback = (
                            math.nan
                            if (math.isnan(prior_leg) or prior_leg <= 0.0)
                            else (height / prior_leg)
                        )
                        confirmed_swings.append(
                            SwingLeg(
                                start_bar=sw_b,
                                end_bar=b0,
                                start_price=sw_p,
                                end_price=p0,
                                direction=direction,
                                is_developing=False,
                                conf_bar=cb0,
                                bars=bars_n,
                                height=height,
                                height_pct=height_pct,
                                height_atr=height_atr,
                                straight=straight,
                                smooth=smooth,
                                accel=accel,
                                overlap=overlap,
                                angle=angle,
                                streak=streak,
                                pullback=pullback,
                                shape=classify_leg_shape(accel, self.build_thresh),
                                start_time=idx[sw_b],
                                end_time=idx[b0],
                            )
                        )
                    sw_prev_p = sw_p
                    sw_p = p0
                    sw_b = b0

            dev_d, dev_ep, dev_eb, dev_ebody = pb.dev_pivot(0)
            dev_swing_dir[i] = dev_d
            dev_pivot_price[i] = dev_ep
            dev_pivot_bar[i] = -1 if dev_eb is None else int(dev_eb)
            dev_pivot_body[i] = dev_ebody
            dev_extended[i] = bit_get(dev_mask, 0)
            last_confirmed_idx[i] = len(confirmed_pivots) - 1

        # Developing leg as of the final bar
        developing_swing: SwingLeg | None = None
        dev_d, dev_ep, dev_eb, _ = pb.dev_pivot(0)
        last_atr = float(atr[-1])
        if dev_d != DIR_IDLE and dev_eb is not None and sw_b is not None and not math.isnan(sw_p):
            eb = int(dev_eb)
            ep = float(dev_ep)
            if eb > sw_b:
                w = eb - sw_b
                bars_n = w + 1
                direction = DIR_UP if dev_d == DIR_UP else DIR_DOWN
                height = abs(ep - sw_p)
                height_pct = (height / sw_p * 100.0) if sw_p > 0.0 else math.nan
                height_atr = (height / last_atr) if (not math.isnan(last_atr) and last_atr > 0.0) else math.nan
                straight, smooth, accel, overlap, angle = _compute_leg_metrics(
                    c, cabs, cflp, covl, w, last_atr, eb, sw_p, ep, direction, self.angle_ref
                )
                streak = _compute_streak(c, w, eb, self.streak_cap)
                prior_leg = math.nan if math.isnan(sw_prev_p) else abs(sw_p - sw_prev_p)
                pullback = (
                    math.nan
                    if (math.isnan(prior_leg) or prior_leg <= 0.0)
                    else (height / prior_leg)
                )
                developing_swing = SwingLeg(
                    start_bar=sw_b,
                    end_bar=eb,
                    start_price=sw_p,
                    end_price=ep,
                    direction=direction,
                    is_developing=True,
                    conf_bar=None,
                    bars=bars_n,
                    height=height,
                    height_pct=height_pct,
                    height_atr=height_atr,
                    straight=straight,
                    smooth=smooth,
                    accel=accel,
                    overlap=overlap,
                    angle=angle,
                    streak=streak,
                    pullback=pullback,
                    shape=classify_leg_shape(accel, self.build_thresh),
                    start_time=idx[sw_b],
                    end_time=idx[eb],
                )

        # Live sideways swing as of the final bar
        live_sideways_swing: SidewaysSwing | None = None
        s_b0, s_len, s_hi, s_lo = swb.sideways_live(0)
        if s_len >= self.sw_min_bars and s_b0 is not None and not math.isnan(s_hi) and not math.isnan(s_lo):
            s_b1 = int(s_b0) + s_len - 1
            n_fit = min(s_len, SW_FIT_CAP)
            top_y0, top_y1 = fit_edge(h, l, s_b1, n_fit, True, last_atr)
            bot_y0, bot_y1 = fit_edge(h, l, s_b1, n_fit, False, last_atr)
            live_sideways_swing = SidewaysSwing(
                start_bar=int(s_b0),
                end_bar=s_b1,
                bars=int(s_len),
                high=float(s_hi),
                low=float(s_lo),
                is_live=True,
                top_y0=top_y0,
                top_y1=top_y1,
                bot_y0=bot_y0,
                bot_y1=bot_y1,
                shape=classify_sideways_shape(top_y0, top_y1, bot_y0, bot_y1),
                start_time=idx[int(s_b0)],
                end_time=idx[s_b1],
            )

        return SwingPivotsResult(
            n=n,
            index=idx,
            theta=self.theta,
            tf=self.tf,
            atr=atr,
            eq_tol=eq_tol_arr,
            hi_first_used=ord_arr,
            confirmed_pivots=confirmed_pivots,
            confirmed_swings=confirmed_swings,
            developing_swing=developing_swing,
            sideways_swings=sideways_swings,
            live_sideways_swing=live_sideways_swing,
            dev_swing_dir=dev_swing_dir,
            dev_pivot_price=dev_pivot_price,
            dev_pivot_bar=dev_pivot_bar,
            dev_pivot_body=dev_pivot_body,
            dev_extended=dev_extended,
            pivot_confirmed=pivot_confirmed,
            confirmed_pivot_idx=confirmed_pivot_idx,
            last_confirmed_idx=last_confirmed_idx,
        )

    @staticmethod
    def detect_mtf(
        frames_by_tf: dict[str, pd.DataFrame],
        base_tf: str | None = None,
        child_df: pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> dict[str, SwingPivotsResult]:
        """Run SwingPivots independently per timeframe, using `auto_theta(tf)` when `theta` is None.

        If `child_df` is provided and `base_tf` is set (or inferred as the finest TF in `frames_by_tf`),
        `child_df` is passed as the intrabar ordering source for that base timeframe (matching SwingLab's
        T0 measured intrabar order). Parent TFs can additionally resolve finer child order when `frames_by_tf`
        contains `base_tf` or `child_df`, or pass `measure_parents=False` (default) to match Pine's
        parent-bar body-guess behavior.
        """
        results: dict[str, SwingPivotsResult] = {}
        if not frames_by_tf:
            return results
        target_base = base_tf
        if target_base is None:
            target_base = min(frames_by_tf.keys(), key=tf_to_seconds)
        for tf_name, frame_df in frames_by_tf.items():
            detector = SwingPivots(tf=tf_name, **kwargs)
            ch = child_df if (tf_name == target_base) else None
            results[tf_name] = detector.detect(frame_df, child_df=ch)
        return results


def align_parent_pivots_to_child(
    parent_result: SwingPivotsResult,
    parent_df: pd.DataFrame,
    child_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Map each parent confirmed pivot (and developing pivot if active) to the child bar that made its extreme.

    Mirrors SwingLab.pine's `f_xring` / `f_xat`: a parent bar carries its open timestamp, whereas the
    actual extreme printed on a specific finer-timeframe bar inside that parent bar.
    """
    if len(parent_df) == 0 or len(child_df) == 0:
        return []

    p_idx = pd.DatetimeIndex(pd.to_datetime(parent_df.index))
    ch_idx = pd.DatetimeIndex(pd.to_datetime(child_df.index))
    ch_ns = _index_ns(ch_idx)
    ch_h = child_df["high"].to_numpy(dtype=np.float64)
    ch_l = child_df["low"].to_numpy(dtype=np.float64)

    n_p = len(parent_df)
    if _is_date_only_index(p_idx):
        lo_pos = np.searchsorted(ch_ns, _index_ns(p_idx.normalize()), side="left")
        hi_pos = np.searchsorted(ch_ns, _index_ns((p_idx + pd.Timedelta(days=1)).normalize()), side="left")
    else:
        p_ns = _index_ns(p_idx)
        lo_pos = np.searchsorted(ch_ns, p_ns, side="left")
        hi_pos = np.empty(n_p, dtype=np.int64)
        if n_p > 1:
            hi_pos[:-1] = lo_pos[1:]
        hi_pos[-1] = len(ch_ns)

    def _exact_child(parent_bar: int, is_high: bool) -> tuple[int | None, Any]:
        a, b = int(lo_pos[parent_bar]), int(hi_pos[parent_bar])
        if b <= a:
            return None, parent_df.index[parent_bar]
        rel = int(np.argmax(ch_h[a:b]) if is_high else np.argmin(ch_l[a:b]))
        ci = a + rel
        return ci, child_df.index[ci]

    aligned: list[dict[str, Any]] = []
    for p in parent_result.confirmed_pivots:
        c_bar, c_time = _exact_child(p.bar, p.is_high)
        aligned.append(
            {
                "parent_bar": p.bar,
                "parent_time": p.time,
                "child_bar": c_bar,
                "exact_time": c_time,
                "price": p.price,
                "is_high": p.is_high,
                "tag": p.tag,
                "conf_bar": p.conf_bar,
                "is_developing": False,
            }
        )
    dev = parent_result.developing_pivot
    if dev.direction != DIR_IDLE and dev.bar is not None and dev.is_high is not None:
        c_bar, c_time = _exact_child(dev.bar, dev.is_high)
        aligned.append(
            {
                "parent_bar": dev.bar,
                "parent_time": dev.time,
                "child_bar": c_bar,
                "exact_time": c_time,
                "price": dev.price,
                "is_high": dev.is_high,
                "tag": dev.tag,
                "conf_bar": None,
                "is_developing": True,
            }
        )
    return aligned


def detect_swing_pivots(
    df: pd.DataFrame,
    theta: float | None = None,
    tf: str = "1D",
    atr_length: int = 14,
    eq_tol_atr: float = 0.1,
    eq_tol: float | np.ndarray | None = None,
    struct_confirm: bool = True,
    intrabar: bool = True,
    sw_min_bars: int = 1,
    child_df: pd.DataFrame | None = None,
    hi_first: Sequence[int] | np.ndarray | None = None,
    angle_ref: float = 1.0,
    build_thresh: float = 0.05,
    streak_cap: int = 300,
) -> SwingPivotsResult:
    """Convenience function wrapping `SwingPivots(...).detect(...)`."""
    return SwingPivots(
        theta=theta,
        tf=tf,
        atr_length=atr_length,
        eq_tol_atr=eq_tol_atr,
        eq_tol=eq_tol,
        struct_confirm=struct_confirm,
        intrabar=intrabar,
        sw_min_bars=sw_min_bars,
        angle_ref=angle_ref,
        build_thresh=build_thresh,
        streak_cap=streak_cap,
    ).detect(df, child_df=child_df, hi_first=hi_first)
