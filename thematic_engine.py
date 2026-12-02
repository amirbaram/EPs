"""Thematic Scoring & Emerging Sector/Theme Engine.

Analyzes multi-timeframe relative strength across 124 sectors and 163 themes
from data/perf_history/groups.parquet (1W, 1M, 3M, YTD).
Applies pattern recognition for:
- 🚀 Velocity Surge (W1 >= 75th, M3 < 60th)
- ⚡ Multi-TF Power Cluster (W1, M1 >= 70th, M3 >= 60th)
- 📈 Acceleration Cascade (W1 > M1 > M3 >= 65th)
- 👑 Top Board Persistence (>=3 horizons in Top Quartile)
- ⚠️ Severe Headwind Veto (M1 < 35th and M3 < 35th)

Integrates historical EP outcome feedback (Incubator Score) and persists
learned scores to data/thematic_scores.json.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

import labels

STORE_PATH = Path("data/thematic_scores.json")
GROUPS_PARQUET = Path("data/perf_history/groups.parquet")
STUDY_PARQUET = Path("data/simulations/ep_combined_study.parquet")

_THEMATIC_ENGINE_CACHE: Optional[Dict[str, Any]] = None


class ThematicScoringEngine:
    def __init__(self, force_rebuild: bool = False):
        self.groups_df: Optional[pd.DataFrame] = None
        self.ep_df: Optional[pd.DataFrame] = None
        self.scores: Dict[str, Any] = {}
        self.latest_date_str: str = ""
        self._store_mtime: float = 0.0
        self.load_or_build(force_rebuild=force_rebuild)

    def load_or_build(self, force_rebuild: bool = False):
        if not force_rebuild and STORE_PATH.exists():
            try:
                # If groups.parquet is newer than our stored JSON, force rebuild
                if GROUPS_PARQUET.exists() and GROUPS_PARQUET.stat().st_mtime > STORE_PATH.stat().st_mtime:
                    pass
                else:
                    with open(STORE_PATH, "r") as f:
                        self.scores = json.load(f)
                    self.latest_date_str = self.scores.get("latest_date", "")
                    self._store_mtime = STORE_PATH.stat().st_mtime
                    if self.scores.get("themes") and self.scores.get("sectors"):
                        return
            except Exception as e:
                print(f"Failed to load cached thematic scores: {e}")

        self.rebuild_scores()

    def rebuild_scores(self):
        if not GROUPS_PARQUET.exists():
            print("WARNING: groups.parquet not found!")
            return

        print("ThematicScoringEngine: Loading performance history...")
        self.groups_df = pd.read_parquet(GROUPS_PARQUET)
        self.groups_df["date_str"] = self.groups_df["date"].dt.strftime("%Y-%m-%d")
        self.latest_date_str = self.groups_df["date_str"].max()

        # Load historical EP outcomes for incubator feedback
        incubator_feedback = {}
        if STUDY_PARQUET.exists():
            try:
                self.ep_df = pd.read_parquet(STUDY_PARQUET)
                # Compute historical performance per theme & sector
                for kind, col in [("theme", "theme"), ("sector", "sector")]:
                    grp = self.ep_df.groupby(col).agg(
                        n=("symbol", "count"),
                        win20=("ret_20d", lambda x: float((x > 0).mean() * 100)),
                        monsters=("outcome", lambda x: float((x == "Runaway Monster").mean() * 100)),
                        traps=("breached_d1_low_5d", lambda x: float(x.mean() * 100))
                    )
                    for name, r in grp.iterrows():
                        if r["n"] >= 5:
                            # Edge bonus: high monster rate and low trap rate
                            bonus = 0.0
                            if r["monsters"] >= 40.0: bonus += 10.0
                            elif r["monsters"] >= 30.0: bonus += 5.0
                            if r["traps"] <= 20.0: bonus += 5.0
                            elif r["traps"] >= 35.0: bonus -= 10.0
                            incubator_feedback[(kind, name)] = {
                                "bonus": bonus,
                                "n": int(r["n"]),
                                "win20": round(r["win20"], 1),
                                "monsters": round(r["monsters"], 1),
                                "traps": round(r["traps"], 1)
                            }
            except Exception as e:
                print(f"Could not load incubator feedback: {e}")

        # Compute latest percentiles for latest date
        latest_rows = self.groups_df[self.groups_df["date_str"] == self.latest_date_str]
        
        horizons = ["d1", "w1", "m1", "m3", "ytd"]
        records: Dict[str, Dict[str, Any]] = {"themes": {}, "sectors": {}}

        for kind, bucket_key in [("theme", "themes"), ("sector", "sectors")]:
            sub = latest_rows[latest_rows["kind"] == kind].copy()
            if len(sub) < 3:
                continue

            for h in horizons:
                if h in sub.columns:
                    valid = sub.dropna(subset=[h])
                    ranks = valid.set_index("name")[h].rank(pct=True) * 100.0
                    sub[f"{h}_pct"] = sub["name"].map(ranks)
                else:
                    sub[f"{h}_pct"] = 50.0

            for _, r in sub.iterrows():
                name = r["name"]
                d1_p = float(r.get("d1_pct", 50.0)) if pd.notna(r.get("d1_pct")) else 50.0
                w1_p = float(r.get("w1_pct", 50.0)) if pd.notna(r.get("w1_pct")) else 50.0
                m1_p = float(r.get("m1_pct", 50.0)) if pd.notna(r.get("m1_pct")) else 50.0
                m3_p = float(r.get("m3_pct", 50.0)) if pd.notna(r.get("m3_pct")) else 50.0
                ytd_p = float(r.get("ytd_pct", 50.0)) if pd.notna(r.get("ytd_pct")) else 50.0

                d1_ret = round(float(r["d1"]), 2) if pd.notna(r.get("d1")) else 0.0
                w1_ret = round(float(r["w1"]), 2) if pd.notna(r.get("w1")) else 0.0
                m1_ret = round(float(r["m1"]), 2) if pd.notna(r.get("m1")) else 0.0
                m3_ret = round(float(r["m3"]), 2) if pd.notna(r.get("m3")) else 0.0
                ytd_ret = round(float(r["ytd"]), 2) if pd.notna(r.get("ytd")) else 0.0
                member_count = int(r["n"]) if pd.notna(r.get("n")) else 0

                # Base multi-timeframe momentum score (0-100)
                base_score = 0.35 * w1_p + 0.30 * m1_p + 0.20 * m3_p + 0.15 * ytd_p

                # Add historical incubator feedback bonus
                fb = incubator_feedback.get((kind, name), {})
                bonus = fb.get("bonus", 0.0)
                final_score = float(np.clip(base_score + bonus, 0.0, 100.0))

                # Archetype Detection
                archetypes = []
                badge_type = "neutral"
                
                # 1. Severe Headwind Veto Check
                if m1_p < 35.0 and m3_p < 35.0:
                    archetypes.append("Severe Headwind (Hard Veto)")
                    badge_type = "veto"
                else:
                    if w1_p >= 75.0 and m3_p < 60.0:
                        archetypes.append("Velocity Surge")
                        badge_type = "surge"
                    if w1_p >= 70.0 and m1_p >= 70.0 and m3_p >= 60.0:
                        archetypes.append("Multi-TF Power Cluster")
                        if badge_type != "surge": badge_type = "power"
                    if w1_p > m1_p and m1_p > m3_p and w1_p >= 65.0:
                        archetypes.append("Acceleration Cascade")
                        if badge_type == "neutral": badge_type = "acceleration"
                    top_q_cnt = sum([w1_p >= 75.0, m1_p >= 75.0, m3_p >= 75.0, ytd_p >= 75.0])
                    if top_q_cnt >= 3:
                        archetypes.append("Top Board Persistence")
                        if badge_type == "neutral": badge_type = "persistence"

                primary_archetype = archetypes[0] if archetypes else ("Leading Trend" if final_score >= 60 else ("Neutral Consolidation" if final_score >= 40 else "Lagging Drag"))

                records[bucket_key][name] = {
                    "name": name,
                    "kind": kind,
                    "score": round(final_score, 1),
                    "base_score": round(base_score, 1),
                    "bonus": bonus,
                    "d1_pct": round(d1_p, 1),
                    "w1_pct": round(w1_p, 1),
                    "m1_pct": round(m1_p, 1),
                    "m3_pct": round(m3_p, 1),
                    "ytd_pct": round(ytd_p, 1),
                    "d1_ret": d1_ret,
                    "w1_ret": w1_ret,
                    "m1_ret": m1_ret,
                    "m3_ret": m3_ret,
                    "ytd_ret": ytd_ret,
                    "member_count": member_count,
                    "archetypes": archetypes,
                    "primary_archetype": primary_archetype,
                    "badge_type": badge_type,
                    "incubator_history": fb
                }

        self.scores = {
            "latest_date": self.latest_date_str,
            "themes": records["themes"],
            "sectors": records["sectors"]
        }

        # Atomically write to cache
        os.makedirs(STORE_PATH.parent, exist_ok=True)
        tmp_path = STORE_PATH.with_suffix(".tmp")
        with open(tmp_path, "w") as f:
            json.dump(self.scores, f, indent=2)
        os.replace(tmp_path, STORE_PATH)
        if STORE_PATH.exists():
            self._store_mtime = STORE_PATH.stat().st_mtime
        print(f"ThematicScoringEngine: Saved {len(records['themes'])} themes and {len(records['sectors'])} sectors to {STORE_PATH}.")

    def get_group_info(self, kind: str, name: str) -> Dict[str, Any]:
        if kind in ("etf", "spdr"):
            name_up = name.strip().upper()
            try:
                import serve_watchlist
                meta = serve_watchlist.SPDR_ETF_META.get(name_up, {})
                target_sec = meta.get("linked_sector") or meta.get("focus") or meta.get("linked_theme")
                if target_sec:
                    sec_info = self.get_group_info("sector", target_sec)
                    if sec_info and (sec_info.get("score", 50.0) != 50.0 or sec_info.get("archetypes")):
                        res = dict(sec_info)
                        res["name"] = f"{name} ({target_sec})"
                        res["kind"] = "etf"
                        return res
            except Exception:
                pass

        bucket = "themes" if kind == "theme" else "sectors"
        grp_data = self.scores.get(bucket, {})
        if name in grp_data:
            return grp_data[name]
        # Case-insensitive match in primary bucket
        target = name.strip().lower()
        for k, v in grp_data.items():
            if k.lower() == target:
                return v
        # Cross-bucket fallback (e.g. if requested as sector but scored as theme or vice-versa)
        other_bucket = "sectors" if kind == "theme" else "themes"
        other_data = self.scores.get(other_bucket, {})
        if name in other_data:
            return other_data[name]
        for k, v in other_data.items():
            if k.lower() == target:
                return v
        return {
            "name": name,
            "kind": kind,
            "score": 50.0,
            "w1_pct": 50.0, "m1_pct": 50.0, "m3_pct": 50.0, "ytd_pct": 50.0,
            "archetypes": [],
            "primary_archetype": "Neutral Baseline",
            "badge_type": "neutral",
            "incubator_history": {}
        }

    def evaluate_symbol(self, sym: str) -> Dict[str, Any]:
        sec = labels.sector(sym) or "Unknown"
        thms = labels.themes(sym) or []
        sec_info = self.get_group_info("sector", sec)

        # Evaluate ALL themes for this symbol and select the one with highest momentum conviction
        if not thms:
            best_thm_info = self.get_group_info("theme", "General")
        else:
            thm_infos = [self.get_group_info("theme", t) for t in thms]
            # Prioritize themes that are NOT vetoes; take highest score
            best_thm_info = max(thm_infos, key=lambda x: (x["badge_type"] != "veto", x["score"]))

        thm = best_thm_info["name"]
        thm_info = best_thm_info

        # Composite score chooses highest conviction of theme or sector
        best_score = max(thm_info["score"], sec_info["score"])

        # Hard Veto logic: applies ONLY if the stock lacks any leading theme (score < 65)
        # AND its primary theme or sector is stuck in a multi-month severe headwind (bottom 35th percentile)
        is_veto = (thm_info["badge_type"] == "veto" and sec_info["score"] < 60.0) or \
                  (sec_info["badge_type"] == "veto" and thm_info["score"] < 65.0)

        best_archetype = thm_info["primary_archetype"] if thm_info["score"] >= sec_info["score"] else sec_info["primary_archetype"]
        best_badge = thm_info["badge_type"] if thm_info["score"] >= sec_info["score"] else sec_info["badge_type"]
        if is_veto:
            best_badge = "veto"
            best_archetype = "Severe Headwind (Hard Veto)"

        return {
            "symbol": sym,
            "sector": sec,
            "theme": thm,
            "composite_score": round(best_score, 1),
            "is_veto": is_veto,
            "primary_archetype": best_archetype,
            "badge_type": best_badge,
            "theme_info": thm_info,
            "sector_info": sec_info,
        }

    def get_emerging_summary(self) -> Dict[str, Any]:
        themes = list(self.scores.get("themes", {}).values())
        sectors = list(self.scores.get("sectors", {}).values())

        # Top emerging themes: score >= 65 and not veto
        emerging_themes = [t for t in themes if t["score"] >= 65.0 and t["badge_type"] != "veto"]
        emerging_themes.sort(key=lambda x: x["score"], reverse=True)

        # Top emerging sectors
        emerging_sectors = [s for s in sectors if s["score"] >= 65.0 and s["badge_type"] != "veto"]
        emerging_sectors.sort(key=lambda x: x["score"], reverse=True)

        # Headwind Veto list
        headwinds = [t for t in themes if t["badge_type"] == "veto"]
        headwinds.extend([s for s in sectors if s["badge_type"] == "veto"])
        headwinds.sort(key=lambda x: x["score"])

        return {
            "latest_date": self.latest_date_str,
            "total_themes": len(themes),
            "total_sectors": len(sectors),
            "emerging_themes": emerging_themes[:20],
            "emerging_sectors": emerging_sectors[:15],
            "headwind_veto": headwinds[:20],
            "all_themes_ranked": sorted(themes, key=lambda x: x["score"], reverse=True),
            "all_sectors_ranked": sorted(sectors, key=lambda x: x["score"], reverse=True),
        }

    def get_group_stocks(self, name: str, kind: str = "theme") -> Dict[str, Any]:
        """Returns the constituent stocks for a given theme, sector, or ETF, ranked by multi-horizon returns."""
        labels.load()
        syms: List[str] = []
        name_clean = name.strip()
        name_upper = name_clean.upper()

        if kind in ("etf", "spdr") or name_upper in labels.SPDR_INDUSTRY:
            try:
                import serve_watchlist
                syms = list(serve_watchlist.get_etf_constituent_symbols(name_upper, active_only=True))
            except Exception:
                if name_upper in labels.SPDR_INDUSTRY:
                    syms = list(labels.spdr_members(name_upper, list(labels._SECTOR.keys())))
            if not syms:
                syms = list(labels.tickers_in_sector(name)) or list(labels.tickers_in_theme(name))
        elif kind == "theme":
            syms = list(labels.tickers_in_theme(name))
            if not syms:
                syms = list(labels.tickers_in_sector(name))
        else:
            syms = list(labels.tickers_in_sector(name))
            if not syms and name_upper in labels.SPDR_INDUSTRY:
                try:
                    import serve_watchlist
                    syms = list(serve_watchlist.get_etf_constituent_symbols(name_upper, active_only=True))
                except Exception:
                    syms = list(labels.spdr_members(name_upper, list(labels._SECTOR.keys())))
            if not syms:
                syms = list(labels.tickers_in_theme(name))
            if not syms:
                syms = [s for s, sc in (labels._SECTOR or {}).items() if sc.lower() == name.lower()]

        # Filter strictly to institutional active universe (meeting min ADR, min traded volume, min price)
        import universe as uni
        active = uni.active_symbols()
        if active:
            syms = [s for s in syms if s in active and not uni.is_future(s)]

        if not syms:
            return {"group": name, "kind": kind, "count": 0, "info": self.get_group_info(kind, name), "stocks": []}

        tickers_df = None
        for p in [Path("data/perf_history/tickers_2026.parquet"), Path("data/perf_history/tickers_2025.parquet")]:
            if p.exists():
                try:
                    df_t = pd.read_parquet(p)
                    latest_dt = df_t["date"].max()
                    tickers_df = df_t[df_t["date"] == latest_dt].set_index("symbol")
                    break
                except Exception:
                    pass

        ep_counts = {}
        if STUDY_PARQUET.exists():
            try:
                ep_df = pd.read_parquet(STUDY_PARQUET)
                ep_counts = ep_df["symbol"].value_counts().to_dict()
            except Exception:
                pass

        stocks = []
        for sym in syms:
            r = tickers_df.loc[sym] if tickers_df is not None and sym in tickers_df.index else None
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]

            d1 = round(float(r["d1"]), 2) if r is not None and pd.notna(r.get("d1")) else None
            w1 = round(float(r["w1"]), 2) if r is not None and pd.notna(r.get("w1")) else None
            m1 = round(float(r["m1"]), 2) if r is not None and pd.notna(r.get("m1")) else None
            m3 = round(float(r["m3"]), 2) if r is not None and pd.notna(r.get("m3")) else None
            ytd = round(float(r["ytd"]), 2) if r is not None and pd.notna(r.get("ytd")) else None

            px = None
            vol_m = None
            adr_pct = None
            ext_sma50_adr = None
            try:
                import datastore
                b = datastore.load_bars(sym)
                if b is not None and len(b):
                    last_b = b.iloc[-1]
                    px = round(float(last_b["close"]), 2)
                    vol_m = round(float(last_b["volume"] * last_b["close"]) / 1e6, 1)

                    if len(b) >= 20:
                        t20 = b.tail(20)
                        rng_mean = float(((t20["high"] - t20["low"]) / t20["close"].replace(0, np.nan)).mean())
                        if pd.notna(rng_mean) and rng_mean > 0:
                            adr_pct = round(rng_mean * 100.0, 2)
                            d_atr = float(px * rng_mean) if px else 0.0
                            if d_atr > 0 and len(b) >= 20:
                                s50 = float(b["close"].rolling(50, min_periods=10).mean().iloc[-1])
                                ext_sma50_adr = round((px - s50) / d_atr, 2)

                    # Compute returns directly from bar closes if missing or if tickers_df didn't have them
                    if (w1 is None or d1 is None) and len(b) >= 2:
                        c = b["close"].to_numpy(float)
                        n = len(c)
                        if d1 is None and n >= 2 and c[-2] > 0:
                            d1 = round((c[-1] / c[-2] - 1) * 100, 2)
                        if w1 is None and n >= 6 and c[-6] > 0:
                            w1 = round((c[-1] / c[-6] - 1) * 100, 2)
                        if m1 is None and n >= 22 and c[-22] > 0:
                            m1 = round((c[-1] / c[-22] - 1) * 100, 2)
                        if m3 is None and n >= 64 and c[-64] > 0:
                            m3 = round((c[-1] / c[-64] - 1) * 100, 2)
                        if ytd is None and n >= 2:
                            cur_year = b.index[-1].year
                            prior_year_bars = b[b.index.year < cur_year]
                            if len(prior_year_bars) > 0 and prior_year_bars["close"].iloc[-1] > 0:
                                ytd = round((c[-1] / float(prior_year_bars["close"].iloc[-1]) - 1) * 100, 2)
            except Exception:
                pass

            n_eps = int(ep_counts.get(sym, 0))
            stocks.append({
                "symbol": sym,
                "price": px,
                "dvol_m": vol_m,
                "adr_pct": adr_pct,
                "ext_sma50_adr": ext_sma50_adr,
                "d1": d1,
                "w1": w1,
                "m1": m1,
                "m3": m3,
                "ytd": ytd,
                "ep_count": n_eps,
                "has_ep": n_eps > 0
            })

        stocks.sort(key=lambda x: (x["w1"] is not None, x["w1"] if x["w1"] is not None else -9999), reverse=True)

        return {
            "group": name,
            "kind": kind,
            "count": len(stocks),
            "info": self.get_group_info(kind, name),
            "stocks": stocks
        }


def get_thematic_engine(force_rebuild: bool = False) -> ThematicScoringEngine:
    global _THEMATIC_ENGINE_CACHE
    if _THEMATIC_ENGINE_CACHE is None or force_rebuild:
        _THEMATIC_ENGINE_CACHE = ThematicScoringEngine(force_rebuild=force_rebuild)
    elif STORE_PATH.exists() and STORE_PATH.stat().st_mtime > getattr(_THEMATIC_ENGINE_CACHE, "_store_mtime", 0.0):
        _THEMATIC_ENGINE_CACHE = ThematicScoringEngine(force_rebuild=False)
    return _THEMATIC_ENGINE_CACHE


if __name__ == "__main__":
    eng = ThematicScoringEngine()
    summary = eng.get_emerging_summary()
    print(f"\nEngine Date: {summary['latest_date']}")
    print(f"\nTop 10 Emerging Themes:")
    for t in summary["emerging_themes"][:10]:
        print(f"  {t['name']:35s} | Score: {t['score']:4.1f} | Archetype: {t['primary_archetype']:25s} | W1: {t['w1_ret']:+5.1f}% | M1: {t['m1_ret']:+5.1f}%")

    print(f"\nTop 5 Emerging Sectors:")
    for s in summary["emerging_sectors"][:5]:
        print(f"  {s['name']:35s} | Score: {s['score']:4.1f} | Archetype: {s['primary_archetype']:25s} | W1: {s['w1_ret']:+5.1f}% | M1: {s['m1_ret']:+5.1f}%")

    print(f"\nSample Severe Headwinds (Hard Veto):")
    for h in summary["headwind_veto"][:5]:
        print(f"  {h['name']:35s} | Score: {h['score']:4.1f} | M1 Pctile: {h['m1_pct']:4.1f}th | M3 Pctile: {h['m3_pct']:4.1f}th")
