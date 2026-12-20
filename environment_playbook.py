#!/usr/bin/env python3
"""environment_playbook.py — Cross-Setup General Environment Gauge & Playbook Synthesizer.

Synthesizes the three unbiased Two-Layer Follow-Through engines:
  1. Pullbacks (`undercut_follow_through_engine`: MA + Gap + Pivot Low)
  2. Breakouts (`breakout_follow_through_engine`: QM Breakout + HTF + Flat Base)
  3. Episodic Pivots (`follow_through_engine`: Classic / 9M / Big Move / DRE)

Outputs a single actionable market regime gauge, setup priority ranking,
cross-setup theme confluence map, broken/mixed theme warnings, and plain-English
guidance for the Port 8796 General Environment Playbook Panel.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import breakout_follow_through_engine as bo_ft
import follow_through_engine as ep_ft
import undercut_follow_through_engine as uc_ft

_PB_LOCK = threading.Lock()
_PB_CACHE: Dict[Tuple[str, Any, Any, Any], Dict[str, Any]] = {}

_SUB_TO_TAB: Dict[str, str] = {
    "ma": "ma_undercut",
    "gap": "gap_undercut",
    "pivot_low": "undercut_uptrend",
    "qm_breakout": "qm_breakout",
    "high_tight_flag": "high_tight_flag",
    "flat_base": "flat_base",
    "classic": "ep",
    "ep9m": "ep",
    "bigmove": "ep",
    "dre": "ep",
}


def _num(v: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None:
            return default
        f = float(v)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except Exception:
        return default


def _fmt_group_brief(fam_tag: str, row: Dict[str, Any]) -> str:
    ret = _num(row.get("avg_ret_pct"), 0.0) or 0.0
    if fam_tag == "PB":
        wk = _num(row.get("worked_pct"), 0.0) or 0.0
        return f"PB {wk:.0f}% ({ret:+.1f}%)"
    avg_r = _num(row.get("avg_r"))
    if avg_r is not None:
        return f"{fam_tag} {avg_r:+.1f}R ({ret:+.1f}%)"
    wk = _num(row.get("worked_pct"), 0.0) or 0.0
    return f"{fam_tag} {wk:.0f}% ({ret:+.1f}%)"


def _rank_setup_family(
    key: str,
    label: str,
    ft_setup: str,
    default_tab: str,
    st: Dict[str, Any],
    weight_label: str,
) -> Dict[str, Any]:
    g = st.get("gauge") or {}
    tier = str(g.get("tier") or "SELECTIVE / CHOP")
    score = _num(g.get("score"), 45.0) or 45.0
    fast_sc = _num(g.get("fast_score"))
    swing_sc = _num(g.get("swing_score"))
    color = str(st.get("color") or "amber")
    verdict = str(st.get("verdict") or "SELECTIVE")

    bs = st.get("broad_stats") or {}
    ls = st.get("leader_stats") or {}
    b_wk = _num(bs.get("worked_pct"), 0.0) or 0.0
    b_ret = _num(bs.get("avg_ret_pct"), 0.0) or 0.0
    b_r = _num(bs.get("avg_r"))
    b_n = int(bs.get("n") or 0)

    l_wk = _num(ls.get("worked_pct"), 0.0) or 0.0
    l_ret = _num(ls.get("avg_ret_pct"), 0.0) or 0.0
    l_r = _num(ls.get("avg_r"))
    l_n = int(ls.get("n") or 0)
    l_stks = int(ls.get("stocks") or 0)
    wk_themes_cnt = int(ls.get("theme_count") or len(st.get("leading_groups") or []))

    # Identify best & lagging sub-setup from by_type (prefer sample n >= 5)
    bt = st.get("by_type") or {}
    bt_list: List[Tuple[str, Dict[str, Any]]] = [(k, v) for k, v in bt.items() if (v.get("n") or 0) > 0]
    bt_sig = [kv for kv in bt_list if (kv[1].get("n") or 0) >= 5] or bt_list

    def _sub_rank_key(kv: Tuple[str, Dict[str, Any]]) -> Tuple[float, float]:
        v = kv[1]
        r_v = _num(v.get("avg_r"))
        if r_v is not None:
            return (r_v, _num(v.get("worked_pct"), 0.0) or 0.0)
        return (_num(v.get("worked_pct"), 0.0) or 0.0, _num(v.get("avg_ret_pct"), 0.0) or 0.0)

    best_sub_key = ""
    best_sub_label = label
    best_sub_metric = ""
    weak_sub_note = ""
    if bt_sig:
        best_sub_key, best_v = max(bt_sig, key=_sub_rank_key)
        best_sub_label = str(best_v.get("label") or best_sub_key)
        b_s_ret = _num(best_v.get("avg_ret_pct"), 0.0) or 0.0
        b_s_r = _num(best_v.get("avg_r"))
        b_s_wk = _num(best_v.get("worked_pct"), 0.0) or 0.0
        if b_s_r is not None:
            best_sub_metric = f"{b_s_wk:.0f}% intact+ ({b_s_r:+.2f}R, {b_s_ret:+.1f}%, n={best_v.get('n')})"
        else:
            best_sub_metric = f"{b_s_wk:.0f}% worked ({b_s_ret:+.1f}%, n={best_v.get('n')})"

        worst_k, worst_v = min(bt_sig, key=_sub_rank_key)
        w_ret = _num(worst_v.get("avg_ret_pct"), 0.0) or 0.0
        w_r = _num(worst_v.get("avg_r"))
        if worst_k != best_sub_key and (w_ret < 0.0 or (w_r is not None and w_r < 0.0)):
            w_lbl = str(worst_v.get("label") or worst_k)
            if w_r is not None:
                weak_sub_note = f"Lagging: {w_lbl} ({w_r:+.2f}R, {w_ret:+.1f}%, n={worst_v.get('n')})"
            else:
                weak_sub_note = f"Lagging: {w_lbl} ({w_ret:+.1f}%, n={worst_v.get('n')})"

    suggested_tab = _SUB_TO_TAB.get(best_sub_key, default_tab)
    if key == "breakouts" and best_sub_key == "high_tight_flag" and tier not in ("BROAD TAILWIND", "CONSTRUCTIVE"):
        # In selective/rotation regimes, direct default setup button to QM Breakout if HTF has tiny/chop sample
        qm_v = bt.get("qm_breakout") or {}
        if (_num(qm_v.get("avg_r"), 0.0) or 0.0) > 0.20:
            suggested_tab = "qm_breakout"
    elif key == "breakouts" and best_sub_key == "high_tight_flag" and (bt.get("high_tight_flag", {}).get("n") or 0) < 10:
        qm_v = bt.get("qm_breakout") or {}
        if (_num(qm_v.get("avg_r"), 0.0) or 0.0) > 0.25:
            # Keep best_sub_label accurate for card metrics, while button targets active liquid QM tab
            suggested_tab = "qm_breakout"

    if key == "pullbacks":
        broad_summary = f"{b_wk:.0f}% worked · {b_ret:+.1f}% ({b_n})"
        leader_summary = f"{l_wk:.0f}% worked · {l_ret:+.1f}% ({l_stks} stks)" if l_n > 0 else "No qualifying leader themes"
    else:
        b_r_s = f"{b_r:+.2f}R" if b_r is not None else "—"
        l_r_s = f"{l_r:+.2f}R" if l_r is not None else "—"
        broad_summary = f"{b_wk:.0f}% intact+ · {b_r_s} ({b_ret:+.1f}%, n={b_n})"
        leader_summary = f"{l_wk:.0f}% intact+ · {l_r_s} ({l_ret:+.1f}%, {l_stks} stks)" if l_n > 0 else "No qualifying leader themes"

    # Composite family priority score for ordering
    leader_ret_sc = max(0.0, min(100.0, 50.0 + l_ret * 5.0))
    prio = 0.50 * score + 0.30 * min(100.0, l_wk) + 0.20 * leader_ret_sc
    if tier == "BROAD HEADWIND":
        prio -= 20.0
    if wk_themes_cnt == 0:
        prio -= 10.0

    return {
        "key": key,
        "label": label,
        "weight_label": weight_label,
        "ft_setup": ft_setup,
        "suggested_tab": suggested_tab,
        "tier": tier,
        "score": round(score, 1),
        "fast_score": round(fast_sc, 1) if fast_sc is not None else None,
        "swing_score": round(swing_sc, 1) if swing_sc is not None else None,
        "color": color,
        "verdict": verdict,
        "broad_worked_pct": round(b_wk, 1),
        "broad_avg_ret_pct": round(b_ret, 2),
        "broad_avg_r": round(b_r, 2) if b_r is not None else None,
        "broad_n": b_n,
        "broad_summary": broad_summary,
        "leader_worked_pct": round(l_wk, 1),
        "leader_avg_ret_pct": round(l_ret, 2),
        "leader_avg_r": round(l_r, 2) if l_r is not None else None,
        "leader_n": l_n,
        "leader_stocks": l_stks,
        "leader_summary": leader_summary,
        "working_theme_count": wk_themes_cnt,
        "working_themes": [str(r.get("name") or "") for r in (st.get("leading_groups") or [])[:4]],
        "best_sub_key": best_sub_key,
        "best_sub_label": best_sub_label,
        "best_sub_metric": best_sub_metric,
        "weak_sub_note": weak_sub_note,
        "style_note": str((st.get("lifecycle_insights") or {}).get("style_verdict") or ""),
        "priority_score": round(prio, 1),
    }


def synthesize_environment_playbook(
    ep_st: Dict[str, Any],
    uc_st: Dict[str, Any],
    bo_st: Dict[str, Any],
) -> Dict[str, Any]:
    """Pure cross-setup synthesis of EP, Pullback, and Breakout state briefings."""
    t0 = time.time()
    as_of_date = str(
        uc_st.get("as_of_date")
        or bo_st.get("as_of_date")
        or ep_st.get("as_of_date")
        or ""
    )

    uc_sc = _num((uc_st.get("gauge") or {}).get("score"))
    bo_sc = _num((bo_st.get("gauge") or {}).get("score"))
    ep_sc = _num((ep_st.get("gauge") or {}).get("score"))

    weighted_parts = [
        (uc_sc, 0.40),
        (bo_sc, 0.35),
        (ep_sc, 0.25),
    ]
    w_tot = sum(w for v, w in weighted_parts if v is not None)
    if w_tot > 0:
        comp_score = round(sum(float(v) * w for v, w in weighted_parts if v is not None) / w_tot, 1)
    else:
        comp_score = 50.0

    # Collect working and broken themes across all 3 setup families
    families_spec = [
        ("PB", "undercuts", uc_st),
        ("BO", "breakouts", bo_st),
        ("EP", "ep", ep_st),
    ]
    working_map: Dict[str, Dict[str, Any]] = {}
    broken_map: Dict[str, Dict[str, Any]] = {}

    for fam_tag, ft_setup, st in families_spec:
        for r in st.get("leading_groups") or []:
            name = str(r.get("name") or "").strip()
            if not name:
                continue
            ent = working_map.setdefault(name, {
                "name": name,
                "families": [],
                "ft_setups": {},
                "details": [],
                "rets": [],
                "stocks": 0,
                "strong_hits": 0,
            })
            if fam_tag not in ent["families"]:
                ent["families"].append(fam_tag)
                ent["ft_setups"][fam_tag] = ft_setup
                ent["details"].append(_fmt_group_brief(fam_tag, r))
                ret_v = _num(r.get("avg_ret_pct"), 0.0) or 0.0
                ent["rets"].append(ret_v)
                ent["stocks"] += int(r.get("stocks") or 0)
                if r.get("status") == "Strong":
                    ent["strong_hits"] += 1

        for r in st.get("weak_groups") or []:
            name = str(r.get("name") or "").strip()
            if not name:
                continue
            ent = broken_map.setdefault(name, {
                "name": name,
                "families": [],
                "ft_setups": {},
                "details": [],
                "rets": [],
                "stocks": 0,
            })
            if fam_tag not in ent["families"]:
                ent["families"].append(fam_tag)
                ent["ft_setups"][fam_tag] = ft_setup
                ent["details"].append(_fmt_group_brief(fam_tag, r))
                ret_v = _num(r.get("avg_ret_pct"), 0.0) or 0.0
                ent["rets"].append(ret_v)
                ent["stocks"] += int(r.get("stocks") or 0)

    confluence_working: List[Dict[str, Any]] = []
    single_setup_working: List[Dict[str, Any]] = []
    for name, ent in working_map.items():
        fam_cnt = len(ent["families"])
        avg_ret = round(sum(ent["rets"]) / len(ent["rets"]), 2) if ent["rets"] else 0.0
        primary_fam = ent["families"][0]
        rec = {
            "name": name,
            "family_count": fam_cnt,
            "families": ent["families"],
            "primary_family": primary_fam,
            "ft_setup": ent["ft_setups"][primary_fam],
            "details": " · ".join(ent["details"]),
            "avg_ret_pct": avg_ret,
            "total_stocks": ent["stocks"],
            "strong_hits": ent["strong_hits"],
            "also_weak_in": broken_map[name]["families"] if name in broken_map else [],
        }
        if fam_cnt >= 2:
            confluence_working.append(rec)
        else:
            single_setup_working.append(rec)

    confluence_working.sort(key=lambda x: (-x["family_count"], -x["strong_hits"], -x["avg_ret_pct"], x["name"]))
    single_setup_working.sort(key=lambda x: (-x["strong_hits"], -x["avg_ret_pct"], -x["total_stocks"], x["name"]))
    single_setup_working = single_setup_working[:10]

    broken_themes: List[Dict[str, Any]] = []
    mixed_themes: List[Dict[str, Any]] = []
    for name, ent in broken_map.items():
        avg_ret = round(sum(ent["rets"]) / len(ent["rets"]), 2) if ent["rets"] else 0.0
        work_in = working_map[name]["families"] if name in working_map else []
        primary_fam = ent["families"][0]
        if work_in:
            mixed_note = f"Weak in {'/'.join(ent['families'])} ({avg_ret:+.1f}%); working in {'/'.join(work_in)}"
            mixed_themes.append({
                "name": name,
                "weak_in": ent["families"],
                "working_in": work_in,
                "ft_setup": ent["ft_setups"][primary_fam],
                "details": " · ".join(ent["details"]),
                "mixed_note": mixed_note,
                "avg_ret_pct": avg_ret,
            })
        else:
            broken_themes.append({
                "name": name,
                "family_count": len(ent["families"]),
                "families": ent["families"],
                "ft_setup": ent["ft_setups"][primary_fam],
                "details": " · ".join(ent["details"]),
                "avg_ret_pct": avg_ret,
                "total_stocks": ent["stocks"],
                "mixed_note": "",
            })

    broken_themes.sort(key=lambda x: (-x["family_count"], x["avg_ret_pct"], -x["total_stocks"], x["name"]))
    mixed_themes.sort(key=lambda x: (x["avg_ret_pct"], x["name"]))
    broken_display = (broken_themes[:10] + mixed_themes[:3])[:12]

    # Rank all 3 setup families
    setup_rankings = [
        _rank_setup_family("pullbacks", "Pullbacks (MA / Gap / Pivot Low)", "undercuts", "ma_undercut", uc_st, "40% weight"),
        _rank_setup_family("breakouts", "Breakouts (QM / HTF / Flat Base)", "breakouts", "qm_breakout", bo_st, "35% weight"),
        _rank_setup_family("ep", "Episodic Pivots (EP)", "ep", "ep", ep_st, "25% weight"),
    ]
    setup_rankings.sort(key=lambda r: (-r["priority_score"], -r["score"]))
    for idx, r in enumerate(setup_rankings):
        r["rank"] = idx + 1
        if r["tier"] == "BROAD HEADWIND":
            r["role"] = "Stand Aside / Pilots Only"
        elif idx == 0:
            r["role"] = "#1 Primary Focus"
        elif idx == 1:
            r["role"] = "#2 Active Focus"
        else:
            r["role"] = "#3 Selective Only"

    # Overall environment tier & posture
    tiers = [str((st.get("gauge") or {}).get("tier") or "SELECTIVE / CHOP") for _, _, st in families_spec]
    n_fav = sum(1 for t in tiers if t in ("BROAD TAILWIND", "CONSTRUCTIVE"))
    n_rot = sum(1 for t in tiers if t == "ROTATION / LEADERS")
    n_head = sum(1 for t in tiers if t == "BROAD HEADWIND")
    conf_cnt = len(confluence_working)

    if comp_score >= 70.0 and n_fav >= 2 and n_head == 0:
        tier, short_tier, posture, color = "BROAD TAILWIND", "TAILWIND", "PRESS", "green"
        sizing = "Full Size (75–100% risk — broad tailwind across setups; press A/A+ setups)"
    elif comp_score >= 62.0 and n_fav >= 2 and n_head == 0:
        tier, short_tier, posture, color = "CONSTRUCTIVE", "CONSTRUCTIVE", "ACTIVE", "green"
        sizing = "Normal Size (65–90% risk — favor Working Themes & top RS setups)"
    elif (n_fav + n_rot) >= 2 and (conf_cnt >= 2 or comp_score >= 52.0) and comp_score >= 42.0:
        tier, short_tier, posture, color = "ROTATION / LEADERS", "ROTATION", "SELECTIVE", "cyan"
        sizing = "Normal Size (60–85%) strictly inside Working Themes · Small/Pass outside"
    elif comp_score >= 38.0 and n_head <= 1:
        tier, short_tier, posture, color = "SELECTIVE / CHOP", "CHOP", "CAUTIOUS", "amber"
        sizing = "Small Size (25–50% — high chop risk; top-ranked leaders only)"
    else:
        tier, short_tier, posture, color = "BROAD HEADWIND", "HEADWIND", "DEFENSIVE", "red"
        sizing = "Stay Out / Pilot Size Only (0–25% — broad failures across setups)"

    top1 = setup_rankings[0]
    top2 = setup_rankings[1]
    conf_names = [c["name"] for c in confluence_working[:4]]
    conf_str = ", ".join(conf_names) if conf_names else "none with multi-setup overlap yet"
    multi_brk = [b["name"] for b in broken_themes if b["family_count"] >= 2][:3]
    top_brk = [b["name"] for b in broken_themes[:4]]

    if tier == "BROAD TAILWIND":
        bottom_line = (
            f"Strong broad tailwind ({comp_score:.0f}/100): {top1['label'].split(' (')[0]} & {top2['label'].split(' (')[0]} are working broadly — press risk, led by {conf_str}."
        )
    elif tier == "CONSTRUCTIVE":
        bottom_line = (
            f"Constructive tape ({comp_score:.0f}/100): go offense on {top1['best_sub_label']} & {top2['best_sub_label']} in leading themes ({conf_str})."
        )
    elif tier == "ROTATION / LEADERS":
        bottom_line = (
            f"Do NOT go to cash — and do NOT buy everything. This is a classic Rotation / Stock-Picker's market ({comp_score:.0f}/100): "
            f"broad averages are mixed, while {conf_str} are trending cleanly across setups."
        )
    elif tier == "SELECTIVE / CHOP":
        bottom_line = (
            f"Choppy selective tape ({comp_score:.0f}/100): trade light (25–50% size) only on A+ setups in top working pockets."
        )
    else:
        bottom_line = (
            f"Broad headwind ({comp_score:.0f}/100): Pullbacks, Breakouts, and EPs are failing follow-through — stay in cash / pilot size only until 14d thrust recovers."
        )

    focus_points: List[str] = [
        f"{top1['role']} — {top1['label'].split(' (')[0]} ({top1['score']:.0f}/100, {top1['tier']}): {top1['leader_summary']} inside working themes vs {top1['broad_summary']} broad. Best sub-setup: {top1['best_sub_label']}.",
        f"{top2['role']} — {top2['label'].split(' (')[0]} ({top2['score']:.0f}/100, {top2['tier']}): {top2['leader_summary']} inside working themes vs {top2['broad_summary']} broad. Best sub-setup: {top2['best_sub_label']}.",
    ]
    if confluence_working:
        conf_bullets = "; ".join(f"{c['name']} [{c['family_count']}/3: {c['details']}]" for c in confluence_working[:4])
        focus_points.append(f"Cross-Setup Leader Themes (highest conviction): {conf_bullets}.")
    ep_rank = next((r for r in setup_rankings if r["key"] == "ep"), None)
    if ep_rank and ep_rank["working_themes"]:
        focus_points.append(f"Targeted EPs: broad EP tape is mixed ({ep_rank['broad_summary']}), so restrict EPs to {', '.join(ep_rank['working_themes'][:4])} ({ep_rank['leader_summary']}).")

    avoid_points: List[str] = []
    if multi_brk:
        avoid_points.append(f"Universal Broken Themes (avoid across setups): {', '.join(multi_brk)}.")
    if top_brk:
        avoid_points.append(f"Failing / Broken Pockets: {', '.join(top_brk[:4])}.")
    lag_subs = [r["weak_sub_note"] for r in setup_rankings if r.get("weak_sub_note")]
    if lag_subs:
        avoid_points.append(f"Underperforming Sub-Setups: {'; '.join(lag_subs)}.")
    if mixed_themes:
        mixed_strs = [f"{m['name']} ({m['mixed_note']})" for m in mixed_themes[:2]]
        avoid_points.append(f"Setup-Specific Caution: {'; '.join(mixed_strs)}.")

    risk_points: List[str] = [
        f"Sizing & Stops: {sizing}. Honor close-based stops (1–2 closes < key level / 20 EMA / D1 Low + ATR buffer) instead of tight intraday penny stops.",
        "Regime Triggers: Upgrade to FULL TAILWIND when Pullbacks & Breakouts both hold ≥ 65 score and broad tape clears ≥ +0.35R; step back to CASH if confluence drops to ≤ 1 theme and composite score < 38.",
    ]

    payload = ep_ft._sanitize_for_json({
        "as_of_date": as_of_date,
        "composite_score": comp_score,
        "tier": tier,
        "short_tier": short_tier,
        "posture": posture,
        "color": color,
        "sizing": sizing,
        "headline": bottom_line,
        "setup_scores": {
            "pullbacks": {"score": uc_sc, "tier": (uc_st.get("gauge") or {}).get("tier"), "color": uc_st.get("color")},
            "breakouts": {"score": bo_sc, "tier": (bo_st.get("gauge") or {}).get("tier"), "color": bo_st.get("color")},
            "ep": {"score": ep_sc, "tier": (ep_st.get("gauge") or {}).get("tier"), "color": ep_st.get("color")},
        },
        "setup_rankings": setup_rankings,
        "confluence_working": confluence_working,
        "single_setup_working": single_setup_working,
        "broken_themes": broken_display,
        "mixed_themes": mixed_themes,
        "action_plan": {
            "bottom_line": bottom_line,
            "focus_points": focus_points,
            "avoid_points": avoid_points,
            "risk_points": risk_points,
        },
        "compute_ms": round((time.time() - t0) * 1000.0, 1),
    })
    return payload


def invalidate_cache() -> None:
    with _PB_LOCK:
        _PB_CACHE.clear()


def compute_environment_playbook(force_reload: bool = False) -> Dict[str, Any]:
    """Computes live cross-setup Market Playbook from Pullback, Breakout, and EP engines."""
    ep_st = ep_ft.compute_live_state_briefing(min_close_pos=0.0, force_reload=force_reload)
    uc_st = uc_ft.compute_undercut_state_briefing(uc_type="all", min_close_pos=0.0, min_rs=65.0, force_reload=force_reload)
    bo_st = bo_ft.compute_breakout_state_briefing(bo_type="all", state_mode="all", force_reload=force_reload)

    ckey = (
        str(uc_st.get("as_of_date") or ep_st.get("as_of_date") or ""),
        (ep_st.get("gauge") or {}).get("score"),
        (uc_st.get("gauge") or {}).get("score"),
        (bo_st.get("gauge") or {}).get("score"),
    )
    if not force_reload:
        with _PB_LOCK:
            cached = _PB_CACHE.get(ckey)
        if cached is not None:
            return dict(cached)

    payload = synthesize_environment_playbook(ep_st, uc_st, bo_st)
    with _PB_LOCK:
        _PB_CACHE[ckey] = payload
    return dict(payload)
