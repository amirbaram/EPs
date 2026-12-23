"""OWL Volume Studio RVOL Engine (exact port of Amir's TradingView Pine v6 script).

Features:
- Stock-specific Time-Matched 5m RTH vs 1D/RTH projection using cached `data/live_charts_cache/<SYM>_5m.parquet`
- Optional gap-day front-load adjustment (exact `CURVE_MINS`, `BO_FRACS`, `GAP_FRACS` curves)
- Pre-market volume preservation (never scaled up in RTH projections)
- Calibrated U-Curve fallback when < 5 historical 5m sessions are cached
- 50-day avg volume & 50-day avg $ volume baselines
- OWL Signal Classification: 10D PP, 5D PP, VDU (<= -35% vs 50d avg), >50d DN, >50d UP, Normal
- High Volume Milestones: HVE, HVY (252d), HVQ (63d)
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT_DIR / "data" / "live_charts_cache"
ET_TZ = ZoneInfo("America/New_York")

# Calibrated Intraday Volume Curves (ET RTH 09:30–16:00 = 390 min)
CURVE_MINS: Tuple[float, ...] = (
    0.0, 15.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0,
    210.0, 240.0, 270.0, 300.0, 330.0, 360.0, 375.0, 390.0,
)
BO_FRACS: Tuple[float, ...] = (
    0.0, 0.089, 0.133, 0.215, 0.286, 0.351, 0.410, 0.464,
    0.515, 0.567, 0.618, 0.670, 0.728, 0.800, 0.849, 1.0,
)
GAP_FRACS: Tuple[float, ...] = (
    0.0, 0.110, 0.190, 0.300, 0.380, 0.450, 0.510, 0.560,
    0.610, 0.660, 0.710, 0.760, 0.800, 0.860, 0.910, 1.0,
)

# OWL Volume Colors (matching Pine Script)
COL_PP10 = "#2962FF"
COL_PP5 = "#4FC3F7"
COL_VDU = "#FFD600"
COL_DN_HI = "#F23645"
COL_UP_HI = "#089981"
COL_GREY = "#787B86"


def interp_curve(mins: float, fracs: Tuple[float, ...]) -> float:
    """Exact piecewise linear interpolation matching Pine `f_interpCurve`."""
    if mins <= 0.0:
        return 0.0
    if mins >= 390.0:
        return 1.0
    for i in range(len(CURVE_MINS) - 1):
        m0 = CURVE_MINS[i]
        m1 = CURVE_MINS[i + 1]
        if m0 <= mins <= m1:
            f0 = fracs[i]
            f1 = fracs[i + 1]
            w = (mins - m0) / (m1 - m0) if m1 > m0 else 0.0
            return f0 + w * (f1 - f0)
    return 1.0


def gap_front_load_mult(mins_from_open: float) -> float:
    """Exact GAP/BO front-load multiplier matching Pine `f_gapFrontLoadMult`."""
    bo_f = interp_curve(mins_from_open, BO_FRACS)
    gp_f = interp_curve(mins_from_open, GAP_FRACS)
    return max(1.0, gp_f / bo_f) if bo_f > 0.0 else 1.0


def fmt_dollar_vol(val: float) -> str:
    if not val or val <= 0:
        return "N/A"
    av = abs(val)
    if av >= 1e9:
        return f"${val / 1e9:.2f}B"
    if av >= 1e6:
        return f"${val / 1e6:.2f}M"
    if av >= 1e3:
        return f"${val / 1e3:.1f}K"
    return f"${val:.0f}"


def _et_minutes(ts_sec: int) -> Tuple[dt.date, float]:
    d = dt.datetime.fromtimestamp(int(ts_sec), tz=ET_TZ)
    return d.date(), d.hour * 60.0 + d.minute + d.second / 60.0


def classify_owl_bar(
    eff_vol: float,
    close: float,
    prev_close: float,
    high: float,
    low: float,
    vol_avg_50d: float,
    max_down_10: float,
    max_down_5: float,
    prev_qtr_max: float = 0.0,
    prev_year_max: float = 0.0,
    prev_all_max: float = 0.0,
    bar_count: int = 100,
    vdu_below_avg_pct: float = 35.0,
    pp_require_upper_half: bool = False,
    hve_min_bars: int = 20,
    avg_dollar_vol: float = 0.0,
    bigcap_dollar_vol: float = 500_000_000.0,
) -> Dict[str, Any]:
    """Classify a daily bar (or developing daily bar) with OWL signal colors & HV milestones."""
    bar_range = high - low
    close_pos = (close - low) / bar_range if bar_range > 0 else 0.5
    pp_close_ok = (not pp_require_upper_half) or (close_pos >= 0.5)
    is_up = prev_close > 0 and close > prev_close
    is_dn = prev_close > 0 and close < prev_close

    is_pp_stalled = bool(is_up and bar_range > 0 and close_pos < 0.45 and max_down_10 > 0 and eff_vol > max_down_10)
    is_pp10 = is_up and pp_close_ok and max_down_10 > 0 and eff_vol > max_down_10
    is_pp5 = is_up and pp_close_ok and max_down_5 > 0 and eff_vol > max_down_5

    # Mega-cap VDU relaxation (Gil Morales Dec 22 ORCL -32.7% rule: >= $500M avg $Vol relaxes -35% -> -30%)
    is_bigcap = avg_dollar_vol >= bigcap_dollar_vol and bigcap_dollar_vol > 0
    eff_vdu_pct = min(vdu_below_avg_pct, 30.0) if is_bigcap else vdu_below_avg_pct
    strict_vdu_thr = vol_avg_50d * (1.0 - vdu_below_avg_pct / 100.0) if vol_avg_50d > 0 else 0.0
    eff_vdu_thr = vol_avg_50d * (1.0 - eff_vdu_pct / 100.0) if vol_avg_50d > 0 else 0.0
    is_strict_vdu = vol_avg_50d > 0 and eff_vol <= strict_vdu_thr
    is_bigcap_vdu = bool(is_bigcap and vol_avg_50d > 0 and eff_vol <= eff_vdu_thr and not is_strict_vdu)
    is_vdu = is_strict_vdu or is_bigcap_vdu
    is_light_vol = bool(vol_avg_50d > 0 and not is_vdu and eff_vol <= vol_avg_50d * 0.80)
    vol_vs_avg_pct = round((eff_vol / vol_avg_50d - 1.0) * 100.0, 1) if vol_avg_50d > 0 else 0.0

    is_dn_hi = is_dn and vol_avg_50d > 0 and eff_vol > vol_avg_50d
    is_up_hi = is_up and vol_avg_50d > 0 and eff_vol > vol_avg_50d

    if is_pp10 and not is_pp_stalled:
        color, sig = COL_PP10, "10D PP"
    elif is_pp_stalled:
        color, sig = COL_GREY, "PP Stall"
    elif is_pp5:
        color, sig = COL_PP5, "5D PP"
    elif is_strict_vdu:
        color, sig = COL_VDU, "VDU"
    elif is_bigcap_vdu:
        color, sig = COL_VDU, "Big-Cap VDU"
    elif is_light_vol:
        color, sig = COL_GREY, "Light-Vol"
    elif is_dn_hi:
        color, sig = COL_DN_HI, ">50d DN"
    elif is_up_hi:
        color, sig = COL_UP_HI, ">50d UP"
    else:
        color, sig = COL_GREY, "Normal"

    is_hve = prev_all_max > 0 and bar_count >= hve_min_bars and eff_vol > prev_all_max
    is_hvy = (not is_hve) and prev_year_max > 0 and eff_vol > prev_year_max
    is_hvq = (not is_hve) and (not is_hvy) and prev_qtr_max > 0 and eff_vol > prev_qtr_max
    hv_tag = "HVE" if is_hve else ("HVY" if is_hvy else ("HVQ" if is_hvq else ""))

    return {
        "color": color,
        "signal": sig,
        "is_pp10": is_pp10 and not is_pp_stalled,
        "is_pp5": is_pp5 and not is_pp_stalled,
        "is_pp_stalled": is_pp_stalled,
        "is_vdu": is_vdu,
        "is_bigcap_vdu": is_bigcap_vdu,
        "is_light_vol": is_light_vol,
        "vol_vs_avg_pct": vol_vs_avg_pct,
        "is_hve": is_hve,
        "is_hvy": is_hvy,
        "is_hvq": is_hvq,
        "hv_tag": hv_tag,
    }


def classify_daily_volume_bars(
    bars: List[Dict[str, Any]],
    vdu_below_avg_pct: float = 35.0,
    vol_len: int = 50,
    hvq_len: int = 63,
    hvy_len: int = 252,
) -> List[Dict[str, Any]]:
    """Compute OWL Volume Studio color & tags for every daily bar in a chart series."""
    out: List[Dict[str, Any]] = []
    if not bars:
        return out
    vols = [float(b.get("volume", 0.0) or 0.0) for b in bars]
    closes = [float(b.get("close", 0.0) or 0.0) for b in bars]
    hist_max = 0.0
    cum_vol = 0.0

    for i, b in enumerate(bars):
        v = vols[i]
        c = closes[i]
        h = float(b.get("high", c))
        l = float(b.get("low", c))
        prev_c = closes[i - 1] if i > 0 else c

        if i >= vol_len:
            avg50 = sum(vols[i - vol_len:i]) / vol_len
        elif i >= 5:
            avg50 = cum_vol / i
        else:
            avg50 = 0.0

        def _max_dn(lb: int) -> float:
            mx = 0.0
            for j in range(max(1, i - lb), i):
                if closes[j] < closes[j - 1] and vols[j] > mx:
                    mx = vols[j]
            return mx

        prev_qtr = max(vols[max(0, i - hvq_len):i]) if i > 0 else 0.0
        prev_yr = max(vols[max(0, i - hvy_len):i]) if i > 0 else 0.0
        res = classify_owl_bar(
            eff_vol=v,
            close=c,
            prev_close=prev_c,
            high=h,
            low=l,
            vol_avg_50d=avg50,
            max_down_10=_max_dn(10),
            max_down_5=_max_dn(5),
            prev_qtr_max=prev_qtr,
            prev_year_max=prev_yr,
            prev_all_max=hist_max,
            bar_count=i,
            vdu_below_avg_pct=vdu_below_avg_pct,
        )
        out.append({"time": int(b["time"]), "value": v, "color": res["color"], "signal": res["signal"], "hv_tag": res["hv_tag"]})
        cum_vol += v
        hist_max = max(hist_max, v)
    return out


class TimeMatchedRvolEngine:
    """Computes TradingView-matched Time-Matched 5m / Calibrated U-Curve RVOL with zero IBKR load."""

    def __init__(self, cache_dir: Path = CACHE_DIR, ttl_sec: float = 600.0) -> None:
        self.cache_dir = cache_dir
        self.ttl_sec = ttl_sec
        self._profile_cache: Dict[str, Tuple[float, Dict[dt.date, List[Tuple[float, float]]]]] = {}

    def set_5m_profile(self, symbol: str, profile: Dict[dt.date, List[Tuple[float, float]]]) -> None:
        """Inject a 5m RTH profile (used by unit tests and optional live warm-ups)."""
        self._profile_cache[symbol.upper()] = (time.time(), profile)

    def _load_5m_profile(self, symbol: str) -> Dict[dt.date, List[Tuple[float, float]]]:
        sym = str(symbol or "").strip().upper().lstrip("/")
        now = time.time()
        hit = self._profile_cache.get(sym)
        if hit and (now - hit[0]) < self.ttl_sec:
            return hit[1]

        profile: Dict[dt.date, List[Tuple[float, float]]] = {}
        p = self.cache_dir / f"{sym.replace('/', '_')}_5m.parquet"
        if p.exists():
            try:
                df = pd.read_parquet(p)
                for row in df.itertuples(index=False):
                    d_et, m_et = _et_minutes(int(row.time))
                    if 570.0 <= m_et < 960.0:
                        profile.setdefault(d_et, []).append((m_et, max(0.0, float(row.volume or 0.0))))
            except Exception:
                profile = {}
        self._profile_cache[sym] = (now, profile)
        return profile

    def compute(
        self,
        symbol: str,
        live_vol: float,
        last_price: float,
        open_price: float = 0.0,
        prev_close: float = 0.0,
        daily_stats: Optional[Dict[str, Any]] = None,
        is_future: bool = False,
        now_et: Optional[dt.datetime] = None,
        min_sess_frac: float = 0.05,
        gap_adjust_tm: bool = True,
        gap_thresh_pct: float = 4.0,
        today_rth_vol_override: Optional[float] = None,
        daily_vol_map: Optional[Dict[dt.date, float]] = None,
        vol_len: int = 50,
    ) -> Dict[str, Any]:
        """Return projected RVOL, 9:30→Now RVOL, effective volume, mode & OWL classification."""
        stats = daily_stats or {}
        vol_avg_50d = float(stats.get("vol_avg_50d") or stats.get("avg_vol_20d") or 0.0)
        avg_dollar_vol = float(stats.get("avg_dollar_vol_50d") or (vol_avg_50d * prev_close if prev_close > 0 else 0.0))
        cur_et = now_et or dt.datetime.now(ET_TZ)
        today_date = cur_et.date()
        is_wkday = cur_et.weekday() < 5
        now_min = cur_et.hour * 60.0 + cur_et.minute + cur_et.second / 60.0

        gap_pct = ((open_price - prev_close) / prev_close * 100.0) if (open_price > 0 and prev_close > 0) else 0.0
        is_gap_day = abs(gap_pct) >= gap_thresh_pct

        eff_vol = float(live_vol or 0.0)
        rvol_tod: Optional[float] = None
        sess_frac = 1.0
        mode = "settled"
        used_tm = False
        used_gap = False

        if vol_avg_50d <= 0.0 or live_vol <= 0.0:
            return {
                "rvol": 0.0,
                "rvol_tod": None,
                "eff_vol": eff_vol,
                "sess_frac": 1.0,
                "mode": "n/a",
                "gap_adj": False,
                "avg_dollar_vol": avg_dollar_vol,
                "avg_dollar_vol_str": fmt_dollar_vol(avg_dollar_vol),
                "owl_signal": "Normal",
                "owl_color": COL_GREY,
                "hv_tag": "",
                "is_pp10": False,
                "is_pp5": False,
                "is_pp_stalled": False,
                "is_vdu": False,
                "is_bigcap_vdu": False,
                "is_light_vol": False,
                "vol_vs_avg_pct": 0.0,
                "is_hve": False,
                "is_hvy": False,
                "is_hvq": False,
            }

        if is_future:
            # Futures Globex 23h session rolls at 18:00 ET (1080 min)
            mins_globex = (now_min - 1080.0) if now_min >= 1080.0 else (now_min + 360.0)
            if 0.0 < mins_globex < 1380.0 and (is_wkday or cur_et.weekday() == 6 and now_min >= 1080.0):
                sess_frac = max(min_sess_frac, mins_globex / 1380.0)
                eff_vol = max(live_vol, live_vol / sess_frac)
                mode = "fut_pace"
        elif is_wkday and 570.0 < now_min < 960.0:
            mins_from_open = now_min - 570.0
            profile = self._load_5m_profile(symbol)
            today_bars = profile.get(today_date, [])
            if today_rth_vol_override is not None:
                today_rth_vol = max(0.0, float(today_rth_vol_override))
            elif today_bars:
                today_rth_vol = sum(v for bm, v in today_bars if bm < now_min)
            else:
                today_rth_vol = 0.0

            today_ext_vol = max(0.0, live_vol - today_rth_vol) if today_rth_vol > 0.0 else 0.0
            dvol_lookup = daily_vol_map if daily_vol_map is not None else stats.get("daily_vol_map", {})

            # Time-Matched 5m projection if >= 5 valid historical RTH sessions
            if today_rth_vol > 0.0 and profile:
                past_days = sorted([d for d in profile.keys() if d < today_date], reverse=True)[:vol_len]
                hist_tod_sum = 0.0
                hist_rth_full_sum = 0.0
                hist_1d_sum = 0.0
                valid_days = 0
                for d in past_days:
                    d_bars = profile[d]
                    if not d_bars:
                        continue
                    day_rth_full = sum(v for _, v in d_bars)
                    if day_rth_full <= 0.0:
                        continue
                    day_tod = 0.0
                    for bm, bv in d_bars:
                        if bm < now_min:
                            w = 1.0 if now_min >= (bm + 5.0) else (now_min - bm) / 5.0
                            day_tod += bv * max(0.0, min(1.0, w))
                    day_1d = float(dvol_lookup.get(d, 0.0) or day_rth_full)
                    hist_1d_sum += day_1d
                    hist_rth_full_sum += day_rth_full
                    hist_tod_sum += day_tod
                    valid_days += 1

                if valid_days >= 5 and hist_1d_sum > 0.0 and hist_rth_full_sum > 0.0 and hist_tod_sum > 0.0:
                    gap_mult = gap_front_load_mult(mins_from_open) if (gap_adjust_tm and is_gap_day) else 1.0
                    frac_of_rth = max(min_sess_frac, min(1.0, (hist_tod_sum / hist_rth_full_sum) * gap_mult))
                    rth_to_1d = hist_rth_full_sum / hist_1d_sum
                    frac_of_1d = min(1.0, frac_of_rth * rth_to_1d)
                    avg_hist_tod = hist_tod_sum / valid_days
                    proj_from_1d = today_rth_vol / frac_of_1d if frac_of_1d > 0.0 else live_vol
                    proj_from_rth = today_ext_vol + today_rth_vol / frac_of_rth
                    sess_frac = frac_of_rth
                    eff_vol = max(live_vol, proj_from_1d, proj_from_rth)
                    rvol_tod = round(today_rth_vol / avg_hist_tod, 2) if avg_hist_tod > 0.0 else None
                    mode = "tm_gap" if gap_mult > 1.0 else "tm_5m"
                    used_tm = True
                    used_gap = gap_mult > 1.0

            if not used_tm:
                bo_f = interp_curve(mins_from_open, BO_FRACS)
                gp_f = interp_curve(mins_from_open, GAP_FRACS)
                raw_f = max(bo_f, gp_f) if is_gap_day else bo_f
                sess_frac = max(min_sess_frac, raw_f)
                if today_rth_vol > 0.0:
                    eff_vol = max(live_vol, today_ext_vol + today_rth_vol / sess_frac)
                else:
                    eff_vol = max(live_vol, live_vol / sess_frac)
                mode = "curve_gap" if is_gap_day else "curve"
                used_gap = is_gap_day
        else:
            mode = "ext" if (is_wkday and now_min < 570.0) else "settled"

        rvol = round(eff_vol / vol_avg_50d, 2) if vol_avg_50d > 0.0 else 0.0
        owl = classify_owl_bar(
            eff_vol=eff_vol,
            close=last_price,
            prev_close=prev_close,
            high=float(stats.get("live_high") or last_price),
            low=float(stats.get("live_low") or last_price),
            vol_avg_50d=vol_avg_50d,
            max_down_10=float(stats.get("max_down_10", 0.0) or 0.0),
            max_down_5=float(stats.get("max_down_5", 0.0) or 0.0),
            prev_qtr_max=float(stats.get("prev_qtr_max", 0.0) or 0.0),
            prev_year_max=float(stats.get("prev_year_max", 0.0) or 0.0),
            prev_all_max=float(stats.get("prev_all_max", 0.0) or 0.0),
            bar_count=int(stats.get("bar_count", 100) or 100),
            avg_dollar_vol=avg_dollar_vol,
        )

        return {
            "rvol": rvol,
            "rvol_tod": rvol_tod,
            "eff_vol": round(eff_vol, 0),
            "sess_frac": round(sess_frac, 4),
            "mode": mode,
            "gap_adj": used_gap,
            "avg_dollar_vol": avg_dollar_vol,
            "avg_dollar_vol_str": fmt_dollar_vol(avg_dollar_vol),
            "owl_signal": owl["signal"],
            "owl_color": owl["color"],
            "hv_tag": owl["hv_tag"],
            "is_pp10": owl["is_pp10"],
            "is_pp5": owl["is_pp5"],
            "is_pp_stalled": owl["is_pp_stalled"],
            "is_vdu": owl["is_vdu"],
            "is_bigcap_vdu": owl["is_bigcap_vdu"],
            "is_light_vol": owl["is_light_vol"],
            "vol_vs_avg_pct": owl["vol_vs_avg_pct"],
            "is_hve": owl["is_hve"],
            "is_hvy": owl["is_hvy"],
            "is_hvq": owl["is_hvq"],
        }
