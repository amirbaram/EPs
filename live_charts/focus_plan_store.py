"""Shared Action Focus List Prep Store (Gil Morales 360° + Martin Luk Cross-Check).

Persisted at `data/action_focus_plan.json` so both Port 8799 (Live Charts) and
Port 8792 (Martin Luk Studio) share the exact same nightly 2-way prep board:
  - Thematic clustering of Amir's Focus watchlist
  - 20-day daily return correlation peer-dedup warnings (corr >= 0.72 inside theme)
  - Automatic Long Trigger / Short Flip Line / Inverse ETF Proxy (overridable by user)
  - Cross-reference badges against Martin Luk's watchlists (`luk_*.txt`)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from bookmap.config import resolve_instrument
from .morales_context import compute_morales_setup_context, compute_qqq_regime, get_inverse_proxy
from .pine_indicators import _load_daily_df

ROOT_DIR = Path(__file__).resolve().parent.parent
FOCUS_PLAN_PATH = ROOT_DIR / "data" / "action_focus_plan.json"
WATCHLIST_DIR = ROOT_DIR / "data" / "watchlists"

_LUK_LIST_FILES: Tuple[Tuple[str, str], ...] = (
    ("LEAD", "luk_leading.txt"),
    ("LONG", "luk_consider_long.txt"),
    ("SHORT", "luk_consider_short.txt"),
    ("LAG", "luk_lagging.txt"),
    ("POTENT", "luk_potent.txt"),
    ("WK_LDR", "luk_weekly_leaders.txt"),
)

_BOARD_CACHE: Dict[str, Any] = {"ts": 0.0, "key": (), "data": None}
_BOARD_TTL_SEC = 15.0


def _norm_sym(sym: str) -> str:
    return str(sym or "").strip().upper().lstrip("/")


def load_focus_notes() -> Dict[str, Dict[str, Any]]:
    if not FOCUS_PLAN_PATH.exists():
        return {}
    try:
        data = json.loads(FOCUS_PLAN_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_focus_note(
    symbol: str,
    long_trigger: Optional[str] = None,
    short_flip: Optional[str] = None,
    inverse_proxy: Optional[str] = None,
    notes: Optional[str] = None,
    pinned: Optional[bool] = None,
) -> Dict[str, Any]:
    sym = _norm_sym(symbol)
    if not sym:
        return {}
    all_notes = load_focus_notes()
    entry = dict(all_notes.get(sym) or {})
    if long_trigger is not None:
        entry["long_trigger"] = str(long_trigger).strip()
    if short_flip is not None:
        entry["short_flip"] = str(short_flip).strip()
    if inverse_proxy is not None:
        entry["inverse_proxy"] = str(inverse_proxy).strip().upper()
    if notes is not None:
        entry["notes"] = str(notes).strip()
    if pinned is not None:
        entry["pinned"] = bool(pinned)
    entry["updated_ts"] = int(time.time())
    all_notes[sym] = entry
    FOCUS_PLAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    FOCUS_PLAN_PATH.write_text(json.dumps(all_notes, indent=2), encoding="utf-8")
    _BOARD_CACHE["ts"] = 0.0
    return entry


def load_luk_membership_map() -> Dict[str, List[str]]:
    """Map ticker -> list of Martin Luk watchlist tags from `data/watchlists/luk_*.txt`."""
    membership: Dict[str, List[str]] = {}
    for tag, fname in _LUK_LIST_FILES:
        p = WATCHLIST_DIR / fname
        if not p.exists():
            continue
        try:
            for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
                line = raw.strip()
                if not line or line.startswith("#"):
                    continue
                sym = line.split(":")[-1].strip().upper()
                if sym:
                    membership.setdefault(sym, []).append(tag)
        except Exception:
            continue
    return membership


def _load_theme_sector(sym: str) -> Tuple[str, str]:
    try:
        import labels

        labels.load()
        sec = labels.sector(sym) or "Other"
        th = labels.themes(sym) or []
        theme = th[0] if th else sec
        return str(sec), str(theme)
    except Exception:
        return "Other", "Other"


def detect_peer_redundancy(
    cluster_items: List[Dict[str, Any]],
    returns_map: Dict[str, pd.Series],
    corr_threshold: float = 0.72,
) -> List[Dict[str, Any]]:
    """Flag correlated peer pairs inside a theme cluster (Gil's CRWD vs PANW dedup rule)."""
    warnings: List[Dict[str, Any]] = []
    syms = [it["symbol"] for it in cluster_items if it["symbol"] in returns_map]
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            a, b = syms[i], syms[j]
            sa, sb = returns_map[a], returns_map[b]
            joined = pd.concat([sa, sb], axis=1, join="inner").dropna().tail(20)
            if len(joined) < 12:
                continue
            corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
            if math.isfinite(corr) and corr >= corr_threshold:
                warnings.append({
                    "pair": [a, b],
                    "corr": round(corr, 2),
                    "message": f"{a} & {b} corr {corr:.2f} — consider keeping 1–2 leaders (Gil dedup rule)",
                })
    return warnings


def build_focus_prep_board(
    symbols: List[str],
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Build the curated 360° Action Focus List prep board with theme clusters & dedup alerts."""
    clean_syms: List[str] = []
    seen: Set[str] = set()
    for raw in symbols:
        s = _norm_sym(raw)
        if not s or s in seen:
            continue
        seen.add(s)
        clean_syms.append(s)

    now = time.monotonic()
    key = tuple(clean_syms)
    if (
        not force_refresh
        and _BOARD_CACHE.get("data") is not None
        and _BOARD_CACHE.get("key") == key
        and (now - float(_BOARD_CACHE.get("ts", 0.0))) < _BOARD_TTL_SEC
    ):
        return _BOARD_CACHE["data"]

    notes_map = load_focus_notes()
    luk_map = load_luk_membership_map()
    qqq_regime = compute_qqq_regime()

    items: List[Dict[str, Any]] = []
    skipped_futures: List[str] = []
    returns_map: Dict[str, pd.Series] = {}

    for sym in clean_syms:
        try:
            spec = resolve_instrument(sym)
            if spec.is_future:
                skipped_futures.append(sym)
                continue
        except Exception:
            pass

        ctx = compute_morales_setup_context(sym, tf="5m", is_future=False)
        sec, theme = _load_theme_sector(sym)
        # Keep clean group clustering using primary theme (or sector fallback)
        group = theme if (theme and theme not in ("--", "Unassigned", "Other")) else sec
        u_note = notes_map.get(sym) or {}
        p360 = ctx.get("plan_360") or {}
        luk_m = ctx.get("luk_metrics") or {}
        sg = ctx.get("swing_guide") or {}

        df_d = _load_daily_df(sym)
        if df_d is not None and len(df_d) >= 15:
            rets = pd.to_numeric(df_d["close"], errors="coerce").pct_change().dropna().tail(30)
            returns_map[sym] = rets

        def_long = (
            f"{p360.get('long_anchor', '—')} @ {p360.get('long_anchor_px')}"
            if p360.get("long_anchor_px") is not None
            else "—"
        )
        def_short = (
            f"{p360.get('short_flip_lbl', '—')} @ {p360.get('short_flip_px')}"
            if p360.get("short_flip_px") is not None
            else "—"
        )
        inv_proxy = u_note.get("inverse_proxy") or p360.get("inverse_proxy") or get_inverse_proxy(sym) or ""

        items.append({
            "symbol": sym,
            "sector": sec,
            "theme": group,
            "enabled": bool(ctx.get("enabled")),
            "as_of_date": ctx.get("as_of_date"),
            "last_price": ctx.get("last_price"),
            "is_ipo": bool(ctx.get("is_ipo")),
            "grade": ctx.get("grade") or "—",
            "rs_rating": ctx.get("rs_rating"),
            "stage2_ok": bool(ctx.get("stage2_ok")),
            "bias_360": p360.get("bias_360") or "WAIT",
            "long_anchor": p360.get("long_anchor"),
            "long_anchor_px": p360.get("long_anchor_px"),
            "long_dist_pct": p360.get("long_dist_pct"),
            "within_3pct_rule": bool(p360.get("within_3pct_rule")),
            "short_flip_lbl": p360.get("short_flip_lbl"),
            "short_flip_px": p360.get("short_flip_px"),
            "long_trigger": u_note.get("long_trigger") or def_long,
            "short_flip": u_note.get("short_flip") or def_short,
            "inverse_proxy": inv_proxy,
            "notes": u_note.get("notes") or "",
            "pinned": bool(u_note.get("pinned")),
            "owl_tags": list(ctx.get("owl_tags") or []),
            "luk_lists": list(luk_map.get(sym) or []),
            "chop_uc_rate_20d": luk_m.get("chop_uc_rate_20d"),
            "is_choppy": bool(luk_m.get("is_choppy")),
            "dist_w9_pct": luk_m.get("dist_w9_pct"),
            "weekly_air_gap": bool(luk_m.get("weekly_air_gap")),
            "adr14_pct": luk_m.get("adr14_pct"),
            "is_quiet_leader_pb": bool(luk_m.get("is_quiet_leader_pb")),
            "ema9_trail": sg.get("ema9"),
            "ema20_trail": sg.get("ema20"),
            "ema20_armed": bool(sg.get("ema20_armed")),
        })

    # Group by theme cluster & run peer correlation dedup check
    clusters_dict: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        clusters_dict.setdefault(it["theme"], []).append(it)

    clusters: List[Dict[str, Any]] = []
    all_peer_warnings: List[Dict[str, Any]] = []
    for theme_name, c_items in sorted(clusters_dict.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        c_items.sort(key=lambda x: (0 if x["pinned"] else 1, 0 if x["bias_360"] in ("LONG", "SHORT", "TWO-WAY") else 1, -(x["rs_rating"] or 0)))
        pw = detect_peer_redundancy(c_items, returns_map)
        for w in pw:
            w["theme"] = theme_name
        all_peer_warnings.extend(pw)
        clusters.append({
            "theme": theme_name,
            "count": len(c_items),
            "peer_warnings": pw,
            "items": c_items,
        })

    payload = {
        "ok": True,
        "updated_ts": int(time.time()),
        "qqq_regime": qqq_regime,
        "total_equities": len(items),
        "skipped_futures": skipped_futures,
        "peer_warning_count": len(all_peer_warnings),
        "peer_warnings": all_peer_warnings,
        "clusters": clusters,
        "items": items,
    }
    _BOARD_CACHE["ts"] = now
    _BOARD_CACHE["key"] = key
    _BOARD_CACHE["data"] = payload
    return payload
