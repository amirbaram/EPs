"""Offline zero-lookahead Order-Flow & Zone Reaction edge analyzer for Bookmap Parquet sessions.

Replays recorded `{SYM}_{TAG}_l2.parquet` and `{SYM}_{TAG}_trades.parquet` streams strictly
chronologically (zero lookahead), optionally hydrated with `{TAG}_meta.json` zones & structural
levels, and evaluates forward mid-price outcomes across multiple horizons.

Usage:
    .venv/bin/python analyze_bookmap_edge.py
    .venv/bin/python analyze_bookmap_edge.py --symbol NQ --out docs/bookmap_edge_report.md
    .venv/bin/python analyze_bookmap_edge.py --include-synthetic --include-tiny
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import defaultdict
import datetime as dt
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq

from bookmap.book_state import OrderBookState
from bookmap.config import SESSIONS_DIR, resolve_instrument
from bookmap.detectors import MicrostructureEngine
from bookmap.eps_levels import load_eps_structural_levels
from bookmap.pivot_zones import DEFAULT_PIVOT_TFS, build_causal_trendlab_pivot_zones
from bookmap.protocol import BookLevel, DetectorEvent
from bookmap.replay_engine import ParquetReplayFeed
from bookmap.zones import ZoneReactionTracker, ZoneStore, build_auto_zones

_PAIR_RE = re.compile(r"^(?P<sym>[A-Za-z0-9.\-]+)_(?P<tag>\d{8}_\d{6}.*?)_l2\.parquet$")


def discover_sessions(
    sessions_dir: Path = SESSIONS_DIR,
    symbol_filter: Optional[str] = None,
    session_filter: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Find matching `_l2.parquet` / `_trades.parquet` session pairs + optional `_meta.json`."""
    root = Path(sessions_dir)
    if not root.exists():
        return []
    sym_f = symbol_filter.strip().upper() if symbol_filter else None
    ses_f = session_filter.strip() if session_filter else None
    discovered: List[Dict[str, Any]] = []

    for l2_path in sorted(root.glob("*_l2.parquet")):
        m = _PAIR_RE.match(l2_path.name)
        if m:
            sym = m.group("sym").upper()
            tag = m.group("tag")
        else:
            stem = l2_path.name[: -len("_l2.parquet")]
            parts = stem.split("_", 1)
            sym = parts[0].upper()
            tag = parts[1] if len(parts) > 1 else stem

        if sym_f and sym != sym_f:
            continue
        if ses_f and ses_f not in tag and ses_f not in l2_path.name:
            continue

        trades_path = root / f"{sym}_{tag}_trades.parquet"
        if not trades_path.exists():
            # Case-insensitive fallback if filename preserved original case
            alt = l2_path.with_name(l2_path.name[: -len("_l2.parquet")] + "_trades.parquet")
            trades_path = alt if alt.exists() else trades_path

        meta_path = root / f"{tag}_meta.json"
        meta_exists = meta_path.exists()

        l2_rows = 0
        tr_rows = 0
        sources: set[str] = set()
        min_ts = None
        max_ts = None
        try:
            lt = pq.read_table(l2_path, columns=["ts_ns", "source"])
            l2_rows = lt.num_rows
            if l2_rows > 0:
                ts_col = lt["ts_ns"].to_pylist()
                min_ts = min(ts_col)
                max_ts = max(ts_col)
                sources.update(str(s).lower() for s in set(lt["source"].to_pylist()) if s)
        except Exception:
            pass
        if trades_path.exists():
            try:
                tt = pq.read_table(trades_path, columns=["ts_ns", "source"])
                tr_rows = tt.num_rows
                if tr_rows > 0:
                    ts_col = tt["ts_ns"].to_pylist()
                    tmin, tmax = min(ts_col), max(ts_col)
                    min_ts = tmin if min_ts is None else min(min_ts, tmin)
                    max_ts = tmax if max_ts is None else max(max_ts, tmax)
                    sources.update(str(s).lower() for s in set(tt["source"].to_pylist()) if s)
            except Exception:
                pass

        duration_sec = round((max_ts - min_ts) / 1e9, 2) if (min_ts is not None and max_ts is not None and max_ts >= min_ts) else 0.0
        is_synthetic = bool(sources) and sources.issubset({"synthetic"})
        primary_source = ",".join(sorted(sources)) if sources else "unknown"

        discovered.append({
            "symbol": sym,
            "session_tag": tag,
            "l2_path": l2_path,
            "trades_path": trades_path if trades_path.exists() else None,
            "meta_path": meta_path if meta_exists else None,
            "l2_rows": l2_rows,
            "trade_rows": tr_rows,
            "duration_sec": duration_sec,
            "source": primary_source,
            "is_synthetic": is_synthetic,
            "is_real": any(s in ("ibkr", "schwab") for s in sources),
        })
    return discovered


def _load_meta(meta_path: Optional[Path]) -> Dict[str, Any]:
    if not meta_path or not Path(meta_path).exists():
        return {}
    try:
        data = json.loads(Path(meta_path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _find_containing_zones(zones: List[Dict[str, Any]], price: float, min_tick: float) -> List[Dict[str, Any]]:
    hits: List[Dict[str, Any]] = []
    for z in zones:
        if not z.get("enabled", True):
            continue
        zlo = float(z["low"])
        zhi = float(z["high"])
        tol = max(1, int(z.get("tol_ticks", 4))) * min_tick
        if zlo - tol - 1e-9 <= price <= zhi + tol + 1e-9:
            hits.append(z)
    # Prefer tightest / most-specific zones first so narrow pivot zones aren't shadowed by wide Drendel gaps
    hits.sort(key=lambda z: (0 if "pivot_tf" in z else (1 if z.get("kind") == "custom" else 2), float(z["high"]) - float(z["low"])))
    return hits


def _find_containing_zone(zones: List[Dict[str, Any]], price: float, min_tick: float) -> Tuple[bool, str, str]:
    hits = _find_containing_zones(zones, price, min_tick)
    if not hits:
        return False, "", ""
    z = hits[0]
    return True, str(z.get("kind", "custom")), str(z.get("label", ""))


def replay_session(
    l2_path: Path,
    trades_path: Optional[Path],
    meta_path: Optional[Path] = None,
    symbol: Optional[str] = None,
    horizons_sec: Sequence[float] = (10, 30, 60, 180, 300),
    zone_eval_interval_ms: float = 200.0,
    pivot_tfs: Sequence[str] = DEFAULT_PIVOT_TFS,
    pivot_tol_mult: float = 1.0,
    pivot_theta: Optional[float] = None,
    dfs_by_tf: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Replay L2 + trade Parquet streams strictly chronologically with zero lookahead."""
    l2_path = Path(l2_path)
    meta = _load_meta(meta_path)
    inferred_sym = symbol
    if not inferred_sym:
        m = _PAIR_RE.match(l2_path.name)
        inferred_sym = m.group("sym") if m else l2_path.name.split("_", 1)[0]
    sym = str(inferred_sym).strip().upper().lstrip("/")

    spec = resolve_instrument(sym)
    book = OrderBookState(spec)

    # Hydrate levels & zones from recorded metadata snapshot if present, else rebuild point-in-time
    levels_map = meta.get("levels_by_symbol", {}) if isinstance(meta.get("levels_by_symbol"), dict) else {}
    zones_map = meta.get("zones_by_symbol", {}) if isinstance(meta.get("zones_by_symbol"), dict) else {}

    if sym in levels_map and isinstance(levels_map[sym], dict):
        book.structural_levels = {str(k): float(v) for k, v in levels_map[sym].items()}
    else:
        book.structural_levels = load_eps_structural_levels(sym)

    if sym in zones_map and isinstance(zones_map[sym], list):
        book.zones = [dict(z) for z in zones_map[sym] if isinstance(z, dict)]
    else:
        zs = ZoneStore()
        auto_z = build_auto_zones(sym, spec, zs.get_settings(sym), ref_price=spec.base_price)
        book.zones = zs.get_custom_zones(sym) + auto_z

    # Load & merge raw stream strictly sorted by ts_ns
    merged: List[Tuple[int, int, str, Dict[str, Any]]] = []
    if l2_path.exists():
        for row in pq.read_table(l2_path).to_pylist():
            merged.append((int(row.get("ts_ns") or 0), 0, "l2", row))
    if trades_path and Path(trades_path).exists():
        for row in pq.read_table(trades_path).to_pylist():
            merged.append((int(row.get("ts_ns") or 0), 1, "trade", row))
    merged.sort(key=lambda x: (x[0], x[1]))

    # Load strictly causal multi-TF TrendLab swing pivot zones
    pivot_counts_by_tf: Dict[str, int] = {}
    pending_pivots: List[Dict[str, Any]] = []
    if pivot_tfs and merged:
        session_start_ns = merged[0][0]
        session_end_ns = merged[-1][0]
        pre_pivots, pending_pivots, pivot_counts_by_tf = build_causal_trendlab_pivot_zones(
            symbol=sym,
            spec=spec,
            session_start_ns=session_start_ns,
            session_end_ns=session_end_ns,
            pivot_tfs=pivot_tfs,
            tol_mult=pivot_tol_mult,
            theta=pivot_theta,
            dfs_by_tf=dfs_by_tf,
        )
        book.zones = list(book.zones) + pre_pivots
    pending_cursor = 0

    detectors = MicrostructureEngine(max_events=5000)
    zone_tracker = ZoneReactionTracker()

    ts_list: List[int] = []
    mid_list: List[float] = []
    spread_list: List[float] = []
    recorded_events: List[Dict[str, Any]] = []

    eval_interval_ns = int(max(50.0, float(zone_eval_interval_ms)) * 1e6)
    last_zone_eval_ns = 0
    sources: set[str] = set()
    l2_count = 0
    trade_count = 0

    def _capture_event(ev: DetectorEvent, ev_ts: int, mid0: float, spread0: float, idx0: int) -> None:
        hits = _find_containing_zones(book.zones, ev.price, spec.min_tick)
        in_z = bool(hits)
        z_kind = str(hits[0].get("kind", "custom")) if hits else "open_air"
        z_lbl = str(hits[0].get("label", "")) if hits else ""
        pivot_hit = next((h for h in hits if "pivot_tf" in h), None)

        m = ev.metrics or {}
        if ev.event_type in ("ZONE_ENTRY", "ZONE_REACTION"):
            in_z = True
            z_kind = str(m.get("zone_kind") or z_kind or "custom")
            z_lbl = ev.level_context or z_lbl
            p_tf = str(m.get("pivot_tf") or "")
            p_side = str(m.get("pivot_side") or "")
            p_tag = str(m.get("pivot_tag") or "")
            p_fresh = str(m.get("pivot_freshness") or "")
        else:
            p_tf = str(pivot_hit.get("pivot_tf") or "") if pivot_hit else ""
            p_side = str(pivot_hit.get("pivot_side") or "") if pivot_hit else ""
            p_tag = str(pivot_hit.get("pivot_tag") or "") if pivot_hit else ""
            p_fresh = str(pivot_hit.get("pivot_freshness") or "") if pivot_hit else ""

        recorded_events.append({
            "event_type": ev.event_type,
            "ts_ns": ev_ts,
            "price": float(ev.price),
            "score": int(ev.score),
            "bias": str(ev.bias),
            "level_context": str(ev.level_context or z_lbl),
            "summary": str(ev.summary or ""),
            "verdict": str(m.get("verdict") or ""),
            "in_zone": bool(in_z),
            "zone_kind": z_kind if in_z else "open_air",
            "pivot_tf": p_tf,
            "pivot_side": p_side,
            "pivot_tag": p_tag,
            "pivot_freshness": p_fresh,
            "mid0": float(mid0),
            "spread0": float(spread0),
            "event_idx": int(idx0),
        })

    for ts_ns, _, kind, row in merged:
        # Activate any TrendLab pivot zones whose confirming bar just closed at or before ts_ns (zero lookahead)
        while pending_cursor < len(pending_pivots) and pending_pivots[pending_cursor]["available_ts_ns"] <= ts_ns:
            book.zones.append(pending_pivots[pending_cursor])
            pending_cursor += 1
        src = str(row.get("source") or "").lower()
        if src:
            sources.add(src)
        emitted: List[DetectorEvent] = []
        if kind == "l2":
            l2_count += 1
            bids, asks = ParquetReplayFeed.parse_l2_row(row)
            snap = book.apply_l2_snapshot(bids, asks, ts_ns=ts_ns, source=src or "replay", record_history=False)
            emitted.extend(detectors.on_l2_snapshot(book, snap))
        else:
            trade_count += 1
            unrep = bool(row.get("unreported", False))
            raw_side = str(row.get("side") or "unknown")
            side_arg = raw_side if raw_side in ("buy", "sell") else None
            classified = book.apply_trade(
                price=float(row.get("price") or 0.0),
                size=float(row.get("size") or 0.0),
                ts_ns=ts_ns,
                side=side_arg,
                unreported=unrep,
                source=src or "replay",
            )
            if not classified.unreported:
                zone_tracker.record_trade(sym, classified.price, classified.side, classified.size, classified.ts_ns)
                emitted.extend(detectors.on_trade(book, classified))

        bb, ba = book.best_bid, book.best_ask
        mid = book.mid_price if (bb > 0 and ba > 0) else book.last_price
        spread = (ba - bb) if (bb > 0 and ba > 0 and ba >= bb) else 0.0
        if mid > 0:
            ts_list.append(ts_ns)
            mid_list.append(float(mid))
            spread_list.append(float(spread))
            cur_idx = len(ts_list) - 1
            for ev in emitted:
                _capture_event(ev, ts_ns, mid, spread, cur_idx)

            if book.zones and (ts_ns - last_zone_eval_ns) >= eval_interval_ns:
                last_zone_eval_ns = ts_ns
                _, z_events = zone_tracker.evaluate(
                    book=book,
                    zones=book.zones,
                    ofi=detectors.get_ofi(sym),
                    recent_events=detectors.get_recent_events(sym, 50),
                    now_ns=ts_ns,
                )
                for zev in z_events:
                    detectors.events.append(zev)
                    _capture_event(zev, ts_ns, mid, spread, cur_idx)

    duration_sec = round((ts_list[-1] - ts_list[0]) / 1e9, 2) if len(ts_list) >= 2 else 0.0
    median_spread_ticks = round(statistics.median(spread_list) / spec.min_tick, 2) if spread_list else 0.0

    return {
        "symbol": sym,
        "min_tick": float(spec.min_tick),
        "multiplier": float(spec.multiplier),
        "l2_rows": l2_count,
        "trade_rows": trade_count,
        "total_points": len(ts_list),
        "duration_sec": duration_sec,
        "source": ",".join(sorted(sources)) if sources else "unknown",
        "is_synthetic": bool(sources) and sources.issubset({"synthetic"}),
        "zones_count": len(book.zones),
        "pivot_zones_by_tf": pivot_counts_by_tf,
        "median_spread_ticks": median_spread_ticks,
        "horizons_sec": [float(h) for h in horizons_sec],
        "ts_list": ts_list,
        "mid_list": mid_list,
        "spread_list": spread_list,
        "events": recorded_events,
    }


def _agg_directional_bucket(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    gross = [r["gross_ticks"] for r in rows]
    net = [r["net_ticks"] for r in rows]
    mfe = [r["mfe_ticks"] for r in rows]
    mae = [r["mae_ticks"] for r in rows]
    mean_net = statistics.mean(net)
    mean_gross = statistics.mean(gross)
    mean_mfe = statistics.mean(mfe)
    mean_mae = statistics.mean(mae)
    if n >= 2:
        sd_net = statistics.stdev(net)
        t_stat = (mean_net / (sd_net / math.sqrt(n))) if sd_net > 1e-12 else 0.0
    else:
        t_stat = 0.0
    return {
        "n": n,
        "mean_gross_ticks": round(mean_gross, 2),
        "median_gross_ticks": round(statistics.median(gross), 2),
        "mean_net_ticks": round(mean_net, 2),
        "hit_rate_gross": round(sum(1 for g in gross if g > 0) / n, 3),
        "hit_rate_net": round(sum(1 for x in net if x > 0) / n, 3),
        "mean_mfe_ticks": round(mean_mfe, 2),
        "mean_mae_ticks": round(mean_mae, 2),
        "mfe_mae_ratio": round(mean_mfe / abs(mean_mae), 2) if abs(mean_mae) > 1e-9 else None,
        "t_stat": round(t_stat, 2),
        "sample_warning": "LOW_N (<20)" if n < 20 else "",
    }


def evaluate_outcomes(
    replays: Sequence[Dict[str, Any]],
    horizons_sec: Sequence[float] = (10, 30, 60, 180, 300),
) -> Dict[str, Any]:
    """Compute zero-lookahead forward returns, MFE/MAE, and In-Zone vs Open-Air comparisons."""
    horizons = [float(h) for h in horizons_sec]
    dir_buckets: Dict[Tuple[str, str, float], List[Dict[str, Any]]] = defaultdict(list)
    verdict_buckets: Dict[Tuple[str, float], List[Dict[str, Any]]] = defaultdict(list)
    zone_entry_buckets: Dict[Tuple[str, float], List[Dict[str, Any]]] = defaultdict(list)
    pivot_dir_buckets: Dict[Tuple[str, str, float], List[Dict[str, Any]]] = defaultdict(list)
    pivot_verdict_buckets: Dict[Tuple[str, str, float], List[Dict[str, Any]]] = defaultdict(list)
    pivot_entry_buckets: Dict[Tuple[str, float], List[Dict[str, Any]]] = defaultdict(list)

    total_events = 0
    total_zone_entries = 0
    zone_entries_with_reaction_15s = 0
    total_pivot_entries = 0

    for rep in replays:
        ts_list = rep["ts_list"]
        mid_list = rep["mid_list"]
        mt = float(rep["min_tick"])
        events = rep["events"]
        if not ts_list or not events:
            continue

        total_events += len(events)
        # Index reaction timestamps for zone-entry follow-up check
        reaction_ts = [e["ts_ns"] for e in events if e["event_type"] == "ZONE_REACTION"]

        for ev in events:
            t0 = ev["ts_ns"]
            idx0 = ev["event_idx"]
            mid0 = ev["mid0"]
            spread0 = ev["spread0"]
            ev_type = ev["event_type"]
            bias = ev["bias"]
            in_zone = ev["in_zone"]
            z_kind = ev["zone_kind"]

            if ev_type == "ZONE_ENTRY":
                total_zone_entries += 1
                p_tf = ev.get("pivot_tf", "")
                p_side = ev.get("pivot_side", "")
                p_fresh = ev.get("pivot_freshness", "")
                is_pivot_ev = bool(p_tf)
                if is_pivot_ev:
                    total_pivot_entries += 1
                has_rx = any(t0 <= rts <= t0 + 15_000_000_000 for rts in reaction_ts)
                if has_rx:
                    zone_entries_with_reaction_15s += 1

                # Approach direction relative to prior 5s mid for bounce-vs-continue baseline
                idx_prev = bisect_left(ts_list, t0 - 5_000_000_000)
                approach_sign = 0.0
                if 0 <= idx_prev < idx0:
                    diff_prev = mid0 - mid_list[idx_prev]
                    if abs(diff_prev) > 1e-12:
                        approach_sign = 1.0 if diff_prev > 0 else -1.0

                for h in horizons:
                    target_ns = t0 + int(h * 1e9)
                    idx_h = bisect_left(ts_list, target_ns, lo=idx0)
                    if idx_h >= len(ts_list):
                        continue
                    delta_ticks = (mid_list[idx_h] - mid0) / mt
                    abs_ticks = abs(delta_ticks)
                    reverted = (delta_ticks * approach_sign < 0) if approach_sign != 0 else None
                    # For pivot side bounce: Swing HIGH bouncing = negative move, Swing LOW bouncing = positive move
                    if p_side == "HIGH":
                        side_reverted = delta_ticks < 0
                    elif p_side == "LOW":
                        side_reverted = delta_ticks > 0
                    else:
                        side_reverted = reverted
                    rec = {"abs_ticks": abs_ticks, "reverted": side_reverted if is_pivot_ev else reverted, "has_rx": has_rx}
                    zone_entry_buckets[("ALL", h)].append(rec)
                    zone_entry_buckets[(z_kind, h)].append(rec)
                    if is_pivot_ev:
                        pivot_entry_buckets[(f"TF:{p_tf}", h)].append(rec)
                        pivot_entry_buckets[("ALL_PIVOTS", h)].append(rec)
                        if p_fresh:
                            pivot_entry_buckets[(f"FRESHNESS:{p_fresh}", h)].append(rec)
                        if p_side:
                            pivot_entry_buckets[(f"SIDE:{p_side}", h)].append(rec)
                continue

            if bias not in ("bull", "bear"):
                continue

            p_tf = ev.get("pivot_tf", "")
            p_side = ev.get("pivot_side", "")
            p_fresh = ev.get("pivot_freshness", "")
            is_pivot_ev = bool(p_tf)
            sign = 1.0 if bias == "bull" else -1.0
            for h in horizons:
                target_ns = t0 + int(h * 1e9)
                idx_h = bisect_left(ts_list, target_ns, lo=idx0)
                if idx_h >= len(ts_list):
                    # Skip horizon extending past session end (strict zero lookahead)
                    continue
                mid_h = mid_list[idx_h]
                gross_ticks = sign * (mid_h - mid0) / mt
                net_ticks = (sign * (mid_h - mid0) - spread0) / mt

                window_mids = mid_list[idx0 : idx_h + 1]
                signed_moves = [sign * (m - mid0) / mt for m in window_mids]
                mfe_ticks = max(0.0, max(signed_moves)) if signed_moves else 0.0
                mae_ticks = min(0.0, min(signed_moves)) if signed_moves else 0.0

                outcome = {
                    "gross_ticks": gross_ticks,
                    "net_ticks": net_ticks,
                    "mfe_ticks": mfe_ticks,
                    "mae_ticks": mae_ticks,
                }
                dir_buckets[(ev_type, "ALL", h)].append(outcome)
                dir_buckets[(ev_type, "IN_ZONE" if in_zone else "OPEN_AIR", h)].append(outcome)
                if in_zone:
                    dir_buckets[(ev_type, f"ZONE:{z_kind}", h)].append(outcome)
                if is_pivot_ev:
                    pivot_dir_buckets[("ALL_PIVOTS", ev_type, h)].append(outcome)
                    pivot_dir_buckets[(f"TF:{p_tf}", ev_type, h)].append(outcome)
                    if p_fresh:
                        pivot_dir_buckets[(f"FRESHNESS:{p_fresh}", ev_type, h)].append(outcome)
                    if p_side:
                        pivot_dir_buckets[(f"SIDE:{p_side}", ev_type, h)].append(outcome)
                        aligned = (p_side == "LOW" and bias == "bull") or (p_side == "HIGH" and bias == "bear")
                        pivot_dir_buckets[("ALIGNED" if aligned else "COUNTER", ev_type, h)].append(outcome)
                if ev_type == "ZONE_REACTION" and ev.get("verdict"):
                    verdict_buckets[(ev["verdict"], h)].append(outcome)
                    if is_pivot_ev:
                        pivot_verdict_buckets[("ALL_PIVOTS", ev["verdict"], h)].append(outcome)
                        pivot_verdict_buckets[(f"TF:{p_tf}", ev["verdict"], h)].append(outcome)

    directional_summary: List[Dict[str, Any]] = []
    for (ev_type, ctx, h), rows in sorted(dir_buckets.items()):
        agg = _agg_directional_bucket(rows)
        directional_summary.append({"event_type": ev_type, "context": ctx, "horizon_sec": h, **agg})

    verdict_summary: List[Dict[str, Any]] = []
    for (verdict, h), rows in sorted(verdict_buckets.items()):
        agg = _agg_directional_bucket(rows)
        verdict_summary.append({"verdict": verdict, "horizon_sec": h, **agg})

    def _summarize_entry_buckets(buckets: Dict[Tuple[str, float], List[Dict[str, Any]]], key_name: str) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for (zctx, h), rows in sorted(buckets.items()):
            n = len(rows)
            rev_rows = [r["reverted"] for r in rows if r["reverted"] is not None]
            out.append({
                key_name: zctx,
                "horizon_sec": h,
                "n": n,
                "mean_abs_move_ticks": round(statistics.mean(r["abs_ticks"] for r in rows), 2),
                "median_abs_move_ticks": round(statistics.median(r["abs_ticks"] for r in rows), 2),
                "bounce_rate": round(sum(1 for x in rev_rows if x) / len(rev_rows), 3) if rev_rows else None,
                "pct_with_reaction_15s": round(sum(1 for r in rows if r["has_rx"]) / n, 3),
                "sample_warning": "LOW_N (<20)" if n < 20 else "",
            })
        return out

    zone_baseline_summary = _summarize_entry_buckets(zone_entry_buckets, "zone_kind")
    pivot_baseline_summary = _summarize_entry_buckets(pivot_entry_buckets, "pivot_bucket")

    pivot_directional_summary: List[Dict[str, Any]] = []
    for (pctx, ev_type, h), rows in sorted(pivot_dir_buckets.items()):
        agg = _agg_directional_bucket(rows)
        pivot_directional_summary.append({"pivot_bucket": pctx, "event_type": ev_type, "horizon_sec": h, **agg})

    pivot_verdicts_summary: List[Dict[str, Any]] = []
    for (pctx, verdict, h), rows in sorted(pivot_verdict_buckets.items()):
        agg = _agg_directional_bucket(rows)
        pivot_verdicts_summary.append({"pivot_bucket": pctx, "verdict": verdict, "horizon_sec": h, **agg})

    return {
        "sessions_count": len(replays),
        "total_duration_sec": round(sum(r["duration_sec"] for r in replays), 2),
        "total_events": total_events,
        "total_zone_entries": total_zone_entries,
        "total_pivot_entries": total_pivot_entries,
        "zone_entries_with_reaction_15s": zone_entries_with_reaction_15s,
        "contains_synthetic": any(r["is_synthetic"] for r in replays),
        "horizons_sec": horizons,
        "sessions": [
            {
                "symbol": r["symbol"],
                "source": r["source"],
                "is_synthetic": r["is_synthetic"],
                "duration_sec": r["duration_sec"],
                "l2_rows": r["l2_rows"],
                "trade_rows": r["trade_rows"],
                "zones_count": r["zones_count"],
                "pivot_zones_by_tf": r.get("pivot_zones_by_tf", {}),
                "median_spread_ticks": r["median_spread_ticks"],
                "events_emitted": len(r["events"]),
            }
            for r in replays
        ],
        "directional": directional_summary,
        "zone_verdicts": verdict_summary,
        "zone_entry_baseline": zone_baseline_summary,
        "pivot_directional": pivot_directional_summary,
        "pivot_verdicts": pivot_verdicts_summary,
        "pivot_zone_baseline": pivot_baseline_summary,
    }


def format_markdown_report(result: Dict[str, Any]) -> str:
    """Format an honest, readable empirical edge report in Markdown."""
    lines: List[str] = []
    lines.append("# Bookmap Order-Flow & Zone Reaction Edge Report")
    lines.append(f"_Generated {dt.datetime.now().isoformat(timespec='seconds')} · Zero-lookahead replay_")
    lines.append("")

    if result.get("contains_synthetic"):
        lines.append("> **WARNING: Contains SYNTHETIC data.** Synthetic feed statistics do NOT represent real market edge.")
        lines.append("")

    lines.append(f"- **Sessions analyzed:** {result['sessions_count']} ({result['total_duration_sec']:.1f}s total)")
    lines.append(f"- **Total detector events:** {result['total_events']}")
    lines.append(f"- **Zone entries (baseline):** {result['total_zone_entries']} ({result['zone_entries_with_reaction_15s']} followed by reaction within 15s)")
    lines.append("")

    lines.append("## Session Summary")
    lines.append("| Symbol | Source | Duration (s) | L2 Rows | Trades | Zones | Med Spread (tks) | Events |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for s in result["sessions"]:
        lines.append(
            f"| {s['symbol']} | {s['source']} | {s['duration_sec']:.1f} | {s['l2_rows']} | "
            f"{s['trade_rows']} | {s['zones_count']} | {s['median_spread_ticks']:.2f} | {s['events_emitted']} |"
        )
    lines.append("")

    lines.append("## Directional Signal Outcomes (Net = After Full-Spread Taker Cost)")
    if not result["directional"]:
        lines.append("_No directional events with complete forward horizons found._")
    else:
        lines.append("| Event | Context | H (s) | N | Gross (tks) | Net (tks) | Hit% G | Hit% N | MFE | MAE | t-stat | Flag |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in result["directional"]:
            lines.append(
                f"| {r['event_type']} | {r['context']} | {r['horizon_sec']:.0f} | {r['n']} | "
                f"{r['mean_gross_ticks']:+.2f} | {r['mean_net_ticks']:+.2f} | "
                f"{r['hit_rate_gross']*100:.1f}% | {r['hit_rate_net']*100:.1f}% | "
                f"{r['mean_mfe_ticks']:.2f} | {r['mean_mae_ticks']:.2f} | {r['t_stat']:+.2f} | {r['sample_warning']} |"
            )
    lines.append("")

    lines.append("## Zone Reaction Verdicts")
    if not result["zone_verdicts"]:
        lines.append("_No decisive zone reactions with complete forward horizons found._")
    else:
        lines.append("| Verdict | H (s) | N | Gross (tks) | Net (tks) | Hit% N | MFE | MAE | t-stat | Flag |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in result["zone_verdicts"]:
            lines.append(
                f"| {r['verdict']} | {r['horizon_sec']:.0f} | {r['n']} | "
                f"{r['mean_gross_ticks']:+.2f} | {r['mean_net_ticks']:+.2f} | "
                f"{r['hit_rate_net']*100:.1f}% | {r['mean_mfe_ticks']:.2f} | {r['mean_mae_ticks']:.2f} | "
                f"{r['t_stat']:+.2f} | {r['sample_warning']} |"
            )
    lines.append("")

    lines.append("## Unconditional Zone-Entry Baseline")
    if not result["zone_entry_baseline"]:
        lines.append("_No zone entries with complete forward horizons found._")
    else:
        lines.append("| Zone Kind | H (s) | N | Mean |Move| (tks) | Med |Move| | Bounce% | Rx≤15s% | Flag |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in result["zone_entry_baseline"]:
            br = f"{r['bounce_rate']*100:.1f}%" if r["bounce_rate"] is not None else "—"
            lines.append(
                f"| {r['zone_kind']} | {r['horizon_sec']:.0f} | {r['n']} | "
                f"{r['mean_abs_move_ticks']:.2f} | {r['median_abs_move_ticks']:.2f} | "
                f"{br} | {r['pct_with_reaction_15s']*100:.1f}% | {r['sample_warning']} |"
            )
    lines.append("")

    lines.append("## TrendLab Swing Pivot Coverage")
    lines.append("| Symbol | 5m | 15m | 1h | 4h | 1D | Other |")
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for s in result["sessions"]:
        pc = s.get("pivot_zones_by_tf") or {}
        other = ", ".join(f"{k}:{v}" for k, v in sorted(pc.items()) if k not in ("5m", "15m", "1h", "4h", "1D")) or "—"
        lines.append(
            f"| {s['symbol']} | {pc.get('5m', 0)} | {pc.get('15m', 0)} | {pc.get('1h', 0)} | "
            f"{pc.get('4h', 0)} | {pc.get('1D', 0)} | {other} |"
        )
    lines.append("")

    lines.append("## TrendLab Pivot Zone-Entry Baseline (By TF, Side & Freshness)")
    if not result.get("pivot_zone_baseline"):
        lines.append("_No TrendLab swing pivot entries with complete forward horizons found._")
    else:
        lines.append("| Pivot Bucket | H (s) | N | Mean |Move| (tks) | Med |Move| | Bounce% | Rx≤15s% | Flag |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for r in result["pivot_zone_baseline"]:
            br = f"{r['bounce_rate']*100:.1f}%" if r["bounce_rate"] is not None else "—"
            lines.append(
                f"| {r['pivot_bucket']} | {r['horizon_sec']:.0f} | {r['n']} | "
                f"{r['mean_abs_move_ticks']:.2f} | {r['median_abs_move_ticks']:.2f} | "
                f"{br} | {r['pct_with_reaction_15s']*100:.1f}% | {r['sample_warning']} |"
            )
    lines.append("")

    lines.append("## Order-Flow Signals Inside TrendLab Swing Pivots (ALIGNED vs COUNTER)")
    if not result.get("pivot_directional"):
        lines.append("_No directional order-flow events inside TrendLab pivot zones with complete horizons._")
    else:
        lines.append("| Pivot Bucket | Event | H (s) | N | Gross (tks) | Net (tks) | Hit% N | MFE | MAE | t-stat | Flag |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in result["pivot_directional"]:
            lines.append(
                f"| {r['pivot_bucket']} | {r['event_type']} | {r['horizon_sec']:.0f} | {r['n']} | "
                f"{r['mean_gross_ticks']:+.2f} | {r['mean_net_ticks']:+.2f} | "
                f"{r['hit_rate_net']*100:.1f}% | {r['mean_mfe_ticks']:.2f} | {r['mean_mae_ticks']:.2f} | "
                f"{r['t_stat']:+.2f} | {r['sample_warning']} |"
            )
    lines.append("")

    lines.append("## Zone Reactions at TrendLab Swing Pivots")
    if not result.get("pivot_verdicts"):
        lines.append("_No decisive zone reactions at TrendLab pivot zones with complete horizons._")
    else:
        lines.append("| Pivot Bucket | Verdict | H (s) | N | Gross (tks) | Net (tks) | Hit% N | MFE | MAE | t-stat | Flag |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in result["pivot_verdicts"]:
            lines.append(
                f"| {r['pivot_bucket']} | {r['verdict']} | {r['horizon_sec']:.0f} | {r['n']} | "
                f"{r['mean_gross_ticks']:+.2f} | {r['mean_net_ticks']:+.2f} | "
                f"{r['hit_rate_net']*100:.1f}% | {r['mean_mfe_ticks']:.2f} | {r['mean_mae_ticks']:.2f} | "
                f"{r['t_stat']:+.2f} | {r['sample_warning']} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze recorded Bookmap Parquet sessions zero-lookahead.")
    parser.add_argument("--dir", default=str(SESSIONS_DIR), help="Sessions directory (default: data/bookmap_sessions)")
    parser.add_argument("--symbol", default=None, help="Filter by symbol (e.g. NQ)")
    parser.add_argument("--session", default=None, help="Filter by session tag substring")
    parser.add_argument("--horizons", default="10,30,60,180,300", help="Comma-separated forward horizons in seconds")
    parser.add_argument("--pivot-tfs", default=",".join(DEFAULT_PIVOT_TFS), help="Comma-separated TrendLab pivot timeframes (default: 5m,15m,1h,4h,1D)")
    parser.add_argument("--no-pivots", action="store_true", help="Disable TrendLab swing pivot zones")
    parser.add_argument("--pivot-tol-mult", type=float, default=1.0, help="Multiplier on default per-TF pivot zone tolerance ticks")
    parser.add_argument("--pivot-theta", type=float, default=None, help="Optional TrendLab ATR reversal theta override")
    parser.add_argument("--include-synthetic", action="store_true", help="Include synthetic simulation sessions")
    parser.add_argument("--include-tiny", action="store_true", help="Include sessions shorter than 30 seconds")
    parser.add_argument("--out", default=None, help="Optional path to write Markdown report")
    parser.add_argument("--json", action="store_true", help="Print JSON output instead of Markdown")
    args = parser.parse_args(argv)

    horizons = [float(x.strip()) for x in args.horizons.split(",") if x.strip()]
    pivot_tfs = () if args.no_pivots else tuple(x.strip() for x in args.pivot_tfs.split(",") if x.strip())
    sessions = discover_sessions(Path(args.dir), symbol_filter=args.symbol, session_filter=args.session)

    selected = []
    skipped = []
    for s in sessions:
        if s["is_synthetic"] and not args.include_synthetic:
            skipped.append(f"{s['symbol']}_{s['session_tag']} (synthetic)")
            continue
        if s["duration_sec"] < 30.0 and not args.include_tiny:
            skipped.append(f"{s['symbol']}_{s['session_tag']} ({s['duration_sec']:.1f}s < 30s)")
            continue
        selected.append(s)

    if not selected:
        msg = "No eligible recorded Bookmap sessions found."
        if skipped:
            msg += f" Skipped: {', '.join(skipped)}. Pass --include-synthetic / --include-tiny to include them."
        print(msg, file=sys.stderr)
        return 1

    replays = [
        replay_session(
            l2_path=s["l2_path"],
            trades_path=s["trades_path"],
            meta_path=s["meta_path"],
            symbol=s["symbol"],
            horizons_sec=horizons,
            pivot_tfs=pivot_tfs,
            pivot_tol_mult=args.pivot_tol_mult,
            pivot_theta=args.pivot_theta,
        )
        for s in selected
    ]
    result = evaluate_outcomes(replays, horizons_sec=horizons)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        md = format_markdown_report(result)
        print(md)
        if args.out:
            out_p = Path(args.out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md, encoding="utf-8")
            print(f"\nSaved report to {out_p}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
