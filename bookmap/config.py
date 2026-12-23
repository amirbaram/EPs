"""Configuration, instrument specifications, and quantization helpers for Bookmap."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SESSIONS_DIR = DATA_DIR / "bookmap_sessions"
SCHWAB_TOKENS_PATH = DATA_DIR / "schwab_tokens.json"
ENV_PATH = ROOT_DIR / ".env"

# Target port presets for IB Gateway and TWS
IBKR_PORT_PRESETS: Dict[str, int] = {
    "gateway_paper": 4002,
    "tws_paper": 7497,
    "gateway_live": 4001,
    "tws_live": 7496,
}

LIVE_PORTS = {4001, 7496}
PAPER_PORTS = {4002, 7497}

# Cross-symbol execution proxy groups (chart full-size liquidity while executing smaller/micro contracts, or vice versa)
PROXY_GROUPS: List[Tuple[str, ...]] = [
    ("NQ", "MNQ", "NNQ"),
    ("ES", "MES", "NES"),
    ("GC", "MGC", "1OZ"),
    ("SI", "SIL", "SIC"),
    ("BTC", "MBT"),
    ("ETH", "MET"),
]

MICRO_PROXY_MAP: Dict[str, str] = {
    "NQ": "MNQ",
    "ES": "MES",
    "GC": "MGC",
    "SI": "SIL",
    "BTC": "MBT",
    "ETH": "MET",
}
FULL_PROXY_MAP: Dict[str, str] = {v: k for k, v in MICRO_PROXY_MAP.items()}

DEFAULT_BLOCK_THRESHOLDS: Dict[str, float] = {
    "NQ": 10.0,
    "ES": 25.0,
    "MNQ": 50.0,
    "NNQ": 100.0,
    "MES": 100.0,
    "NES": 100.0,
    "GC": 15.0,
    "MGC": 40.0,
    "1OZ": 50.0,
    "SI": 10.0,
    "SIL": 25.0,
    "SIC": 50.0,
    "CL": 20.0,
    "BTC": 5.0,
    "MBT": 20.0,
    "ETH": 5.0,
    "MET": 30.0,
}


def default_stop_points(spec: "InstrumentSpec") -> float:
    """Sensible default stop-loss distance in price points / dollars (identical across proxy pairs)."""
    sym = spec.symbol.upper()
    if sym in ("NQ", "MNQ", "NNQ"):
        return 25.0
    if sym in ("ES", "MES", "NES"):
        return 5.0
    if sym in ("GC", "MGC", "1OZ"):
        return 5.0
    if sym in ("SI", "SIL", "SIC"):
        return 0.20
    if sym == "CL":
        return 0.25
    if sym in ("BTC", "MBT"):
        return 200.0
    if sym in ("ETH", "MET"):
        return 15.0
    if not spec.is_future:
        return 1.00
    return round(spec.min_tick * 12, spec.price_decimals)


def execution_symbol_choices(chart_symbol: str) -> List[str]:
    """Return allowed execution contract choices for a chart symbol (e.g. GC -> ['GC', 'MGC', '1OZ'])."""
    sym = str(chart_symbol or "MNQ").strip().upper().lstrip("/")
    for group in PROXY_GROUPS:
        if sym in group:
            return [sym] + [s for s in group if s != sym]
    return [sym]


def default_block_threshold(spec: "InstrumentSpec") -> float:
    """Instrument-scaled single-print threshold for institutional block highlights."""
    if spec.symbol.upper() in DEFAULT_BLOCK_THRESHOLDS:
        return DEFAULT_BLOCK_THRESHOLDS[spec.symbol.upper()]
    return 15.0 if spec.is_future else 5000.0


def _load_dotenv_file(path: Path = ENV_PATH) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not path.exists():
        return out
    try:
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return out


def _env_or_dotenv(key: str, default: str = "") -> str:
    val = os.environ.get(key)
    if val is not None and val != "":
        return val
    return _load_dotenv_file().get(key, default)


@dataclass
class IBKRConfig:
    host: str = "127.0.0.1"
    target: str = "tws_live"  # gateway_paper | tws_paper | gateway_live | tws_live
    port: int = 7496
    # Dedicated IDs avoiding existing EPs scripts (180–279)
    exec_client_id: int = 301
    data_client_id: int = 302
    max_depth_slots: int = 3
    max_tbt_slots: int = 5
    tbt_resub_cooldown_sec: float = 15.0
    use_extra_bidask_tbt: bool = False
    equity_venue_override: str = ""  # "" => SMART (isSmartDepth=True), else ISLAND/ARCA/NYSE
    equity_depth_rows: int = 20  # 10..50 rows/side for US equities (CME futures capped at 10 by IBKR)
    connect_timeout_sec: float = 4.0

    def resolve_port(self) -> int:
        if self.target in IBKR_PORT_PRESETS:
            return IBKR_PORT_PRESETS[self.target]
        return int(self.port)

    @property
    def is_live_port(self) -> bool:
        return self.resolve_port() in LIVE_PORTS

    def to_dict(self) -> dict:
        d = asdict(self)
        d["resolved_port"] = self.resolve_port()
        d["is_live_port"] = self.is_live_port
        return d


@dataclass
class SchwabConfig:
    app_key: str = field(default_factory=lambda: _env_or_dotenv("SCHWAB_APP_KEY", ""))
    app_secret: str = field(default_factory=lambda: _env_or_dotenv("SCHWAB_APP_SECRET", ""))
    callback_url: str = field(
        default_factory=lambda: _env_or_dotenv("SCHWAB_CALLBACK_URL", "https://127.0.0.1:8182")
    )
    token_path: str = str(SCHWAB_TOKENS_PATH)
    # auto_hybrid | ibkr_only | schwab_equities | replay
    data_routing_mode: str = "auto_hybrid"
    enabled: bool = False

    @property
    def is_configured(self) -> bool:
        return bool(self.app_key and self.app_secret)

    @property
    def has_token_file(self) -> bool:
        return Path(self.token_path).exists()

    def to_public_dict(self) -> dict:
        return {
            "configured": self.is_configured,
            "has_token_file": self.has_token_file,
            "callback_url": self.callback_url,
            "token_path": self.token_path,
            "data_routing_mode": self.data_routing_mode,
            "enabled": self.enabled,
            "has_app_key": bool(self.app_key),
            "has_app_secret": bool(self.app_secret),
        }


@dataclass
class RiskConfig:
    max_order_qty: int = 1000
    max_futures_qty: int = 20
    max_micro_futures_qty: int = 100
    max_notional_usd: float = 250_000.0
    max_daily_loss_usd: float = 2_500.0
    fat_finger_ticks: int = 40
    fat_finger_equity_pct: float = 5.0
    override_fat_finger: bool = False
    click_debounce_ms: int = 250
    default_risk_dollars: float = 250.0
    default_fixed_qty: int = 1
    sizing_mode: str = "risk"  # "risk" | "fixed"
    default_stop_ticks: int = 12
    default_equity_stop_ticks: int = 100  # $1.00 on US equities ($0.01 tick)
    default_stop_pts: float = 0.0  # When > 0, overrides legacy tick-based SL defaults across proxy pairs
    default_tp1_r: float = 1.0
    default_tp2_r: float = 2.0
    default_tif: str = "DAY"  # "DAY" | "GTC" | "ERL" | "EPD"
    equity_overnight_routing: bool = False
    split_bracket: bool = True
    auto_breakeven_on_tp1: bool = True
    adaptive_mode: str = "Off"  # "Off" | "Normal" | "Urgent" | "Patient"
    live_armed: bool = False
    reverse_unlocked: bool = False
    allow_outside_rth: bool = True
    account_equity_usd: float = 100_000.0
    max_pos_pct: float = 25.0
    max_pos_cap_enabled: bool = True

    def max_qty_for(self, spec: "InstrumentSpec") -> int:
        if spec.is_micro_future:
            return int(self.max_micro_futures_qty)
        if spec.is_future:
            return int(self.max_futures_qty)
        return int(self.max_order_qty)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class InstrumentSpec:
    symbol: str
    sec_type: str  # "FUT" | "STK"
    exchange: str  # "CME" | "COMEX" | "NYMEX" | "SMART"
    currency: str = "USD"
    min_tick: float = 0.01
    multiplier: float = 1.0
    num_rows: int = 20
    is_smart_depth: bool = True
    price_decimals: int = 2
    default_group_ticks: int = 1
    default_qty: int = 1
    base_price: float = 100.0
    description: str = ""
    ib_symbol: str = ""  # Optional override when IBKR models contract under another root symbol (e.g. SIL -> SI)
    trading_class: str = ""  # Optional IBKR tradingClass filter (e.g. SIL vs SI)

    @property
    def ib_query_symbol(self) -> str:
        return self.ib_symbol or self.symbol

    @property
    def is_future(self) -> bool:
        return self.sec_type.upper() == "FUT"

    @property
    def is_micro_future(self) -> bool:
        return self.is_future and self.symbol.upper() in {"MNQ", "NNQ", "MES", "NES", "MGC", "1OZ", "SIL", "SIC", "MBT", "MET"}

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "sec_type": self.sec_type,
            "exchange": self.exchange,
            "currency": self.currency,
            "min_tick": self.min_tick,
            "multiplier": self.multiplier,
            "num_rows": self.num_rows,
            "is_smart_depth": self.is_smart_depth,
            "price_decimals": self.price_decimals,
            "default_group_ticks": self.default_group_ticks,
            "default_qty": self.default_qty,
            "base_price": self.base_price,
            "description": self.description,
            "is_future": self.is_future,
            "is_micro_future": self.is_micro_future,
            "block_threshold": default_block_threshold(self),
        }


# Built-in CME/COMEX/NYMEX futures and flagship equity specs
DEFAULT_INSTRUMENTS: Dict[str, InstrumentSpec] = {
    "MNQ": InstrumentSpec(
        symbol="MNQ",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.25,
        multiplier=2.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=2,
        base_price=21450.00,
        description="Micro E-mini Nasdaq-100 Futures",
    ),
    "NQ": InstrumentSpec(
        symbol="NQ",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.25,
        multiplier=20.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=2,
        default_qty=1,
        base_price=21450.00,
        description="E-mini Nasdaq-100 Futures",
    ),
    "NNQ": InstrumentSpec(
        symbol="NNQ",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.50,
        multiplier=0.20,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=5,
        base_price=21450.00,
        description="E-nano Nasdaq-100 Futures (CME)",
    ),
    "MES": InstrumentSpec(
        symbol="MES",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.25,
        multiplier=5.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=2,
        base_price=6025.00,
        description="Micro E-mini S&P 500 Futures",
    ),
    "ES": InstrumentSpec(
        symbol="ES",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.25,
        multiplier=50.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=1,
        base_price=6025.00,
        description="E-mini S&P 500 Futures",
    ),
    "NES": InstrumentSpec(
        symbol="NES",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.50,
        multiplier=0.50,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=5,
        base_price=6025.00,
        description="E-nano S&P 500 Futures (CME)",
    ),
    "MGC": InstrumentSpec(
        symbol="MGC",
        sec_type="FUT",
        exchange="COMEX",
        min_tick=0.10,
        multiplier=10.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=2,
        base_price=2680.00,
        description="Micro Gold Futures",
    ),
    "GC": InstrumentSpec(
        symbol="GC",
        sec_type="FUT",
        exchange="COMEX",
        min_tick=0.10,
        multiplier=100.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=1,
        base_price=2680.00,
        description="Gold Futures",
    ),
    "1OZ": InstrumentSpec(
        symbol="1OZ",
        sec_type="FUT",
        exchange="COMEX",
        min_tick=0.25,
        multiplier=1.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=5,
        base_price=2680.00,
        description="1-Ounce Gold Futures (COMEX)",
    ),
    "SI": InstrumentSpec(
        symbol="SI",
        sec_type="FUT",
        exchange="COMEX",
        min_tick=0.005,
        multiplier=5000.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=3,
        default_group_ticks=1,
        default_qty=1,
        base_price=31.500,
        description="Silver Futures (COMEX)",
        trading_class="SI",
    ),
    "SIL": InstrumentSpec(
        symbol="SIL",
        sec_type="FUT",
        exchange="COMEX",
        min_tick=0.005,
        multiplier=1000.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=3,
        default_group_ticks=1,
        default_qty=1,
        base_price=31.500,
        description="Micro Silver Futures (COMEX)",
        ib_symbol="SI",
        trading_class="SIL",
    ),
    "SIC": InstrumentSpec(
        symbol="SIC",
        sec_type="FUT",
        exchange="COMEX",
        min_tick=0.01,
        multiplier=100.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=2,
        base_price=31.50,
        description="100-Ounce Silver Futures (COMEX)",
    ),
    "CL": InstrumentSpec(
        symbol="CL",
        sec_type="FUT",
        exchange="NYMEX",
        min_tick=0.01,
        multiplier=1000.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=1,
        base_price=71.25,
        description="WTI Crude Oil Futures",
    ),
    "MBT": InstrumentSpec(
        symbol="MBT",
        sec_type="FUT",
        exchange="CME",
        min_tick=5.0,
        multiplier=0.1,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=0,
        default_group_ticks=1,
        default_qty=1,
        base_price=46500.0,
        description="Micro Bitcoin Futures (CME)",
    ),
    "BTC": InstrumentSpec(
        symbol="BTC",
        sec_type="FUT",
        exchange="CME",
        min_tick=5.0,
        multiplier=5.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=0,
        default_group_ticks=1,
        default_qty=1,
        base_price=46500.0,
        description="Bitcoin Futures (CME)",
    ),
    "MET": InstrumentSpec(
        symbol="MET",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.50,
        multiplier=0.1,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=1,
        base_price=2500.0,
        description="Micro Ether Futures (CME)",
    ),
    "ETH": InstrumentSpec(
        symbol="ETH",
        sec_type="FUT",
        exchange="CME",
        min_tick=0.50,
        multiplier=50.0,
        num_rows=10,
        is_smart_depth=False,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=1,
        base_price=2500.0,
        description="Ether Futures (CME)",
    ),
    "NVDA": InstrumentSpec(
        symbol="NVDA",
        sec_type="STK",
        exchange="SMART",
        min_tick=0.01,
        multiplier=1.0,
        num_rows=20,
        is_smart_depth=True,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=100,
        base_price=138.50,
        description="NVIDIA Corp.",
    ),
    "AAPL": InstrumentSpec(
        symbol="AAPL",
        sec_type="STK",
        exchange="SMART",
        min_tick=0.01,
        multiplier=1.0,
        num_rows=20,
        is_smart_depth=True,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=100,
        base_price=246.20,
        description="Apple Inc.",
    ),
    "QQQ": InstrumentSpec(
        symbol="QQQ",
        sec_type="STK",
        exchange="SMART",
        min_tick=0.01,
        multiplier=1.0,
        num_rows=20,
        is_smart_depth=True,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=100,
        base_price=522.40,
        description="Invesco QQQ Trust",
    ),
    "SPY": InstrumentSpec(
        symbol="SPY",
        sec_type="STK",
        exchange="SMART",
        min_tick=0.01,
        multiplier=1.0,
        num_rows=20,
        is_smart_depth=True,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=100,
        base_price=601.10,
        description="SPDR S&P 500 ETF Trust",
    ),
}


def resolve_instrument(
    symbol: str,
    venue_override: Optional[str] = None,
    equity_depth_rows: Optional[int] = None,
) -> InstrumentSpec:
    """Resolve symbol into an InstrumentSpec with safe asset-class routing defaults."""
    clean = str(symbol or "MNQ").strip().upper().lstrip("/")
    clamped_eq_rows = max(10, min(50, int(equity_depth_rows))) if equity_depth_rows is not None else None
    if clean in DEFAULT_INSTRUMENTS:
        spec = DEFAULT_INSTRUMENTS[clean]
        if not spec.is_future:
            updates: Dict[str, object] = {}
            if venue_override:
                ov = venue_override.strip().upper()
                if ov and ov != "SMART":
                    updates["exchange"] = ov
                    updates["is_smart_depth"] = False
            if clamped_eq_rows is not None:
                updates["num_rows"] = clamped_eq_rows
            if updates:
                return InstrumentSpec(**{**spec.__dict__, **updates})
        return spec

    # Generic US equity fallback (SMART aggregated BookTrader L2)
    exch = (venue_override or "SMART").strip().upper() or "SMART"
    is_smart = exch == "SMART"
    return InstrumentSpec(
        symbol=clean,
        sec_type="STK",
        exchange=exch,
        currency="USD",
        min_tick=0.01,
        multiplier=1.0,
        num_rows=clamped_eq_rows if clamped_eq_rows is not None else 20,
        is_smart_depth=is_smart,
        price_decimals=2,
        default_group_ticks=1,
        default_qty=100,
        base_price=100.00,
        description=f"{clean} US Equity",
    )


def canonical_symbol_from_ib_contract(contract: Any) -> str:
    """Map an IBKR contract back to our canonical symbol (e.g. SI/tradingClass=SIL/mult=1000 -> SIL)."""
    if contract is None:
        return ""
    sym = str(getattr(contract, "symbol", "") or "").upper()
    tc = str(getattr(contract, "tradingClass", "") or "").upper()
    sec = str(getattr(contract, "secType", "") or "").upper()
    if sec == "FUT" or any(k.is_future and k.ib_query_symbol == sym for k in DEFAULT_INSTRUMENTS.values()):
        if tc and tc in DEFAULT_INSTRUMENTS:
            tc_spec = DEFAULT_INSTRUMENTS[tc]
            if tc_spec.is_future and tc_spec.ib_query_symbol == sym:
                return tc
        mult_raw = getattr(contract, "multiplier", None)
        if mult_raw not in (None, ""):
            try:
                mult_val = float(mult_raw)
                for k, sp in DEFAULT_INSTRUMENTS.items():
                    if sp.is_future and sp.ib_query_symbol == sym:
                        tol = max(1e-6, sp.multiplier * 0.01)
                        if abs(mult_val - sp.multiplier) <= tol:
                            return k
            except Exception:
                pass
    return sym


def price_to_tick(price: float, min_tick: float) -> int:
    """Convert floating-point price into exact integer tick index."""
    if min_tick <= 0:
        raise ValueError(f"min_tick must be positive, got {min_tick}")
    return int(round(float(price) / float(min_tick)))


def tick_to_price(tick_idx: int, min_tick: float, decimals: int = 2) -> float:
    """Convert integer tick index back to quantized float price."""
    return round(int(tick_idx) * float(min_tick), max(decimals, 0))


def quantize_price(price: float, min_tick: float) -> float:
    """Quantize price strictly to the contract's min_tick increment."""
    if min_tick <= 0:
        raise ValueError(f"min_tick must be positive, got {min_tick}")
    # Infer decimals from min_tick (e.g. 0.25 -> 2, 0.1 -> 2, 0.001 -> 3)
    s = f"{min_tick:.10f}".rstrip("0")
    dec = len(s.split(".")[1]) if "." in s else 0
    dec = max(dec, 2)
    ticks = round(float(price) / float(min_tick))
    return round(ticks * float(min_tick), dec)


def compute_risk_qty(
    risk_dollars: float,
    entry: float,
    stop: float,
    multiplier: float = 1.0,
    max_qty: int = 1000,
    min_qty: int = 1,
) -> int:
    """Compute position size from fixed dollar risk and stop distance."""
    dist = abs(float(entry) - float(stop))
    if dist <= 0 or multiplier <= 0 or risk_dollars <= 0:
        return max(0, int(min_qty))
    per_unit_risk = dist * float(multiplier)
    raw_qty = math.floor((float(risk_dollars) / per_unit_risk) + 1e-9)
    if raw_qty < min_qty:
        return int(min_qty)
    return int(min(raw_qty, max_qty))
