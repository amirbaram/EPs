"""Regression tests for Gil Morales Multi-TF Context, QQQ 10/20 Regime, 620 Stretch, Alerts & UC Low Stop."""

from __future__ import annotations

import datetime as dt
import math
import unittest
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from live_charts.alerts_engine import AlertRule, AlertsEngine, default_tf_for_condition
from live_charts.morales_context import classify_qqq_regime_from_df, compute_morales_context_from_dfs
from live_charts.pine_indicators import compute_morales_620

ET = ZoneInfo("America/New_York")


def _make_daily_df(closes: list[float], low_offset: float = 1.0, high_offset: float = 1.0) -> pd.DataFrame:
    dates = pd.bdate_range("2025-01-02", periods=len(closes))
    c = np.array(closes, dtype=np.float64)
    return pd.DataFrame(
        {
            "open": c,
            "high": c + high_offset,
            "low": np.maximum(0.5, c - low_offset),
            "close": c,
            "volume": np.full(len(closes), 1_000_000.0),
        },
        index=dates,
    )


def test_qqq_regime_four_states() -> None:
    # 1. BULL: steady uptrend, close > 10S > 20S & > 21E
    bull_closes = [100.0 + i * 0.5 for i in range(70)]
    r_bull = classify_qqq_regime_from_df(_make_daily_df(bull_closes))
    assert r_bull["state"] == "BULL"
    assert r_bull["tone"] == "ok"

    # 2. PULLBACK: uptrend then dip right under 10S while 10S > 20S and >= 50S
    pb_closes = [100.0 + i * 0.6 for i in range(66)] + [138.0, 136.5, 135.5, 134.8]
    r_pb = classify_qqq_regime_from_df(_make_daily_df(pb_closes))
    assert r_pb["state"] == "PULLBACK"
    assert r_pb["tone"] == "sweet"
    assert "PB" in r_pb["label"]

    # 3. BEAR: sustained downtrend, close < 20S, 10S <= 20S, close < 20E
    bear_closes = [150.0 - i * 0.7 for i in range(70)]
    r_bear = classify_qqq_regime_from_df(_make_daily_df(bear_closes))
    assert r_bear["state"] == "BEAR"
    assert r_bear["tone"] == "err"

    # 4. CHOP: sharp V-turn where close > 10S but 10S <= 20S
    chop_closes = [120.0] * 40 + [120.0 - i * 0.6 for i in range(25)] + [107.0, 109.0, 111.0, 113.0, 114.5]
    r_chop = classify_qqq_regime_from_df(_make_daily_df(chop_closes))
    assert r_chop["state"] == "CHOP"
    assert r_chop["tone"] == "warn"


def test_morales_context_future_bypass() -> None:
    qqq_df = _make_daily_df([100.0 + i * 0.5 for i in range(70)])
    ctx = compute_morales_context_from_dfs(
        symbol="MNQ",
        df_daily=_make_daily_df([100.0] * 70),
        qqq_df=qqq_df,
        is_future=True,
    )
    assert ctx["enabled"] is False
    assert ctx["is_future"] is True
    assert ctx["qqq_regime"]["state"] == "BULL"
    assert ctx["daily_levels"] == {}


def test_morales_context_grade_clean_vs_slice_and_20e_armed() -> None:
    # Realistic Stage 2 uptrend (< 4 ATR from 50 SMA) ending with clean pullback right under 10D SMA
    closes = [100.0 + i * 0.35 for i in range(80)]
    df = _make_daily_df(closes, low_offset=2.0, high_offset=2.0)
    qqq_df = _make_daily_df([400.0 + i * 0.5 for i in range(80)])
    d10 = float(df["close"].rolling(10).mean().iloc[-1])
    d20e = float(df["close"].ewm(span=20, adjust=False).mean().iloc[-1])

    # Session low only undercuts 10D SMA (clean 1/1 MA family)
    ctx_clean = compute_morales_context_from_dfs(
        symbol="NVDA",
        df_daily=df,
        quote={"low": d10 - 0.15, "high": d10 + 1.5, "last": d10 + 0.5},
        qqq_df=qqq_df,
        rs_rating=94,
        now_et=dt.datetime(2025, 6, 10, 14, 30, tzinfo=ET),
    )
    assert ctx_clean["enabled"] is True
    assert ctx_clean["grade"] == "A+"
    assert ctx_clean["stage2_ok"] is True
    assert ctx_clean["undercut_families"] == ["MA"]
    assert ctx_clean["clean_1_of_1"] is True
    assert ctx_clean["multi_slice_warn"] is False
    assert ctx_clean["afternoon_window"] is True
    assert ctx_clean["swing_guide"]["ema20_armed"] is False
    assert "D10_SMA" in ctx_clean["daily_levels"]
    assert "D20_EMA" in ctx_clean["daily_levels"]
    assert "D50_SMA" in ctx_clean["daily_levels"]

    # Create a confirmed prior support gap + undercut both MA and Gap -> multi_slice_warn
    gap_closes = [100.0 + i * 0.4 for i in range(60)] + [129.0 + i * 0.35 for i in range(20)]
    gdf = _make_daily_df(gap_closes, low_offset=0.5, high_offset=0.5)
    # Test the gap intraday once so it becomes a confirmed support gap (without closing below bottom)
    gdf.iloc[65, gdf.columns.get_loc("low")] = float(gdf.iloc[59]["close"]) + 0.5
    gdf.iloc[65, gdf.columns.get_loc("close")] = float(gdf.iloc[65]["open"])
    # Now drop last close below 20-EMA to verify swing_guide ema20_armed=True
    last_e20 = float(gdf["close"].ewm(span=20, adjust=False).mean().iloc[-1])
    gdf.iloc[-1, gdf.columns.get_loc("close")] = last_e20 - 1.5
    gdf.iloc[-1, gdf.columns.get_loc("low")] = last_e20 - 2.0
    ctx_arm = compute_morales_context_from_dfs(
        symbol="TEST",
        df_daily=gdf,
        quote={"low": 120.0, "high": 135.0, "last": 130.0},
        qqq_df=qqq_df,
        rs_rating=92,
        now_et=dt.datetime(2025, 6, 10, 10, 15, tzinfo=ET),
    )
    assert ctx_arm["afternoon_window"] is False
    assert ctx_arm["swing_guide"]["ema20_armed"] is True
    assert ctx_arm["swing_guide"]["ema20_viol_px"] is not None
    assert "SWING_20E_VIOL" in ctx_arm["daily_levels"]


def test_morales_620_macd_stretch_bull() -> None:
    # Flat baseline for 50 bars, then sharp drop (stretching MACD spread), then slight upward hook
    t0 = int(dt.datetime(2025, 6, 10, 9, 30, tzinfo=ET).timestamp())
    closes = [100.0 + math.sin(i * 0.4) * 0.15 for i in range(55)]
    closes += [99.5, 98.8, 97.9, 96.8, 95.6, 94.3, 93.1, 92.4, 92.9]
    bars = [
        {"time": t0 + i * 300, "open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "volume": 10000.0}
        for i, c in enumerate(closes)
    ]
    res = compute_morales_620(bars, is_future=False, tf="5m")
    assert res["enabled"] is True
    assert "macd_stretch_bull" in res["latest"]
    assert "above_vwap" in res["latest"]
    assert res["latest"]["macd_stretch_bull"] is True


def test_alerts_engine_morales_uc_620_combo() -> None:
    assert default_tf_for_condition("morales_uc_620_macd") == "5m"
    assert default_tf_for_condition("morales_uc_620_vwap") == "5m"
    assert default_tf_for_condition("morales_uc_620_stretch") == "5m"

    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
        eng = AlertsEngine(path=Path(td) / "alerts.json")
        eng.rules = [
            AlertRule(id="m1", name="UC MACD", scope="NVDA", condition="morales_uc_620_macd", tf="5m"),
            AlertRule(id="m2", name="UC VWAP", scope="NVDA", condition="morales_uc_620_vwap", tf="5m"),
            AlertRule(id="m3", name="UC Stretch", scope="NVDA", condition="morales_uc_620_stretch", tf="5m"),
        ]
        fake_sig = {
            "morales": {
                "enabled": True,
                "undercut_any": True,
                "undercut_hits": ["UR Low"],
                "multi_slice_warn": False,
                "rs_rating": 95,
                "afternoon_window": True,
                "qqq_regime": {"label": "🔥 QQQ PB 10>20"},
                "m620": {"macd_bull": True, "vwap_bull": True, "above_vwap": True, "macd_stretch_bull": True},
            }
        }
        fired = eng.evaluate_quote(
            {"symbol": "NVDA", "last": 140.0, "bid": 139.98, "ask": 140.02, "volume": 100000},
            pine_signals=fake_sig,
        )
    assert len(fired) == 3
    msgs = [e["message"] for e in fired]
    assert any("BUY SIGNAL" in m and "turned up on 5m" in m and "clean single-level dip" in m and "RS 95" in m and "Afternoon window" in m for m in msgs)
    assert any("reclaimed VWAP" in m for m in msgs)
    assert any("Stretched dip" in m for m in msgs)


def test_das_entry_uc_low_stop_floor_and_cap() -> None:
    import asyncio
    import serve_live_charts as slc

    orig_mode = slc.runtime.app_mode
    orig_exec_conn = slc.runtime.ib_exec.connected
    try:
        slc.runtime.app_mode = "replay"
        slc.runtime.quotes["TESTUC"] = {
            "symbol": "TESTUC",
            "bid": 100.0,
            "ask": 100.0,
            "last": 100.0,
            "low": 99.9,   # too tight -> must hit 1.0% floor
            "high": 101.0,
            "volume": 50000.0,
        }
        slc.runtime._ensure_series("TESTUC", "5m")
        # Make all bars in the synthetic series tight so 1.0% floor triggers regardless of time of day
        for b in slc.runtime.series_map["TESTUC:5m"].bars:
            b["low"] = 99.85
            b["high"] = 100.5
        req_flr = slc.DasEntryRequest(
            symbol="TESTUC",
            action="BUY",
            entry_mode="lmt",
            entry_price=100.0,
            stop_mode="uc_low",
            stop_value=0.2,
            attach_bracket=True,
            qty=10,
        )
        resp_flr = asyncio.run(slc.api_das_entry(req_flr))
        assert resp_flr.status_code == 200
        import json
        body_flr = json.loads(resp_flr.body)
        assert body_flr["ok"] is True
        assert abs(body_flr["stop_dist"] - 1.0) <= 0.02
        assert abs(body_flr["stop_price"] - 99.0) <= 0.02

        # Wide drop -> must cap at 5.0% OWL max (use fresh symbol to bypass duplicate-click debounce)
        slc.runtime.quotes["TESTUC2"] = {
            "symbol": "TESTUC2",
            "bid": 100.0,
            "ask": 100.0,
            "last": 100.0,
            "low": 90.0,
            "high": 101.0,
            "volume": 50000.0,
        }
        slc.runtime._ensure_series("TESTUC2", "5m")
        req_cap = slc.DasEntryRequest(
            symbol="TESTUC2",
            action="BUY",
            entry_mode="lmt",
            entry_price=100.0,
            stop_mode="uc_low",
            stop_value=0.2,
            attach_bracket=True,
            qty=10,
        )
        resp_cap = asyncio.run(slc.api_das_entry(req_cap))
        assert resp_cap.status_code == 200, resp_cap.body.decode()
        body_cap = json.loads(resp_cap.body)
        assert abs(body_cap["stop_dist"] - 5.0) <= 0.02
        assert abs(body_cap["stop_price"] - 95.0) <= 0.02
    finally:
        slc.runtime.app_mode = orig_mode
        slc.runtime.quotes.pop("TESTUC", None)
        slc.runtime.quotes.pop("TESTUC2", None)
        slc.runtime.series_map.pop("TESTUC:5m", None)
        slc.runtime.series_map.pop("TESTUC2:5m", None)
        _ = orig_exec_conn


class TestMoralesLiveCharts(unittest.TestCase):
    def test_all(self) -> None:
        test_qqq_regime_four_states()
        test_morales_context_future_bypass()
        test_morales_context_grade_clean_vs_slice_and_20e_armed()
        test_morales_620_macd_stretch_bull()
        test_alerts_engine_morales_uc_620_combo()
        test_das_entry_uc_low_stop_floor_and_cap()


if __name__ == "__main__":
    unittest.main()
