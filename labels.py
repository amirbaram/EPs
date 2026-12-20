"""Sector + theme labels for tickers, loaded from data/ CSVs. Sector = one industry per ticker
(from a universe snapshot); themes = many-to-many curated tags (seeded from ETF holdings, expanded
by hand). Keyed by yf_symbol. Mirrors marketcap.py: lazy in-memory load, O(1) lookups.

    labels.sector("NVDA")             -> "Semiconductors"
    labels.themes("NVDA")             -> ["Artificial Intelligence", "Semiconductors", ...]
    labels.tickers_in_theme("Space")  -> {"LUNR", "RKLB", ...}    # for future theme-scans
    labels.all_themes()               -> sorted theme names        # for a future filter dropdown
"""
from __future__ import annotations

import csv
import json

import config

INDUSTRIES_FILE = config.DATA_DIR / "industries.csv"
UNIVERSE_FILE = config.DATA_DIR / "universe.csv"
SECTORS_FILE = config.DATA_DIR / "sectors.csv"
THEMES_FILE = config.DATA_DIR / "themes.csv"
TICKER_GROUP_MEMBERSHIP_FILE = config.DATA_DIR / "ticker_group_membership.csv"
PROFILES_FILE = config.DATA_DIR / "profiles.json"

KNOWN_ETFS: set[str] = {
    "AIQ", "AMLP", "ARKG", "ARKK", "BBH", "BETZ", "BLOK", "BOTZ", "BUG", "CIBR",
    "CLOU", "COPX", "DIA", "DRAM", "DRIV", "DTCR", "ESPO", "FCG", "FDN", "GDX", "IBB",
    "IBUY", "IDNA", "IDRV", "IGF", "IGV", "IHF", "IHI", "IPAY", "ITA", "ITB",
    "IWM", "IXC", "IYT", "JETS", "KBE", "KIE", "KRE", "KWEB", "LIT", "MOO", "MSOS",
    "NLR", "OIH", "PBE", "PBJ", "PBW", "PEJ", "PHO", "PPH", "QQQ", "QTUM",
    "REMX", "SCHH", "SIL", "SLV", "SLX", "SMH", "SOCL", "SPY", "SRVR", "TAN", "UFO", "USO", "WGMI",
    "XBI", "XES", "XHS", "XLB", "XLC", "XLE", "XLF", "XLI", "XLK", "XLP",
    "XLRE", "XLU", "XLV", "XLY", "XME", "XOP", "XPH", "XRT", "XSW",
}

# Canonical synonym normalization for themes (merges fragmented/duplicate theme tags)
THEME_ALIASES: dict[str, str] = {
    "Biotechnology": "Biotech",
    "Genomics & Biotech": "Biotech",
    "Genomics & Gene Therapy": "Genomics",
    "Uranium": "Uranium & Nuclear",
    "Defense & Aerospace": "Aerospace & Defense",
    "Autonomous & Electric Vehicles": "EV & Autonomous",
    "Space Economy": "Space & Satellites",
    "Satellites": "Space & Satellites",
    "Rockets & Launch": "Space & Satellites",
    "Cloud Computing": "Cloud",
    "Enterprise Software": "Software",
    "Pharmaceuticals": "Pharma",
    "Gold": "Gold & Gold Miners",
    "Gold Miners": "Gold & Gold Miners",
    "Silver": "Silver & Silver Miners",
    "Silver Miners": "Silver & Silver Miners",
    "Copper": "Copper & Copper Miners",
    "Copper Miners": "Copper & Copper Miners",
    "Online Retail": "E-Commerce",
    "Internet Retail": "E-Commerce",
    "Bitcoin": "Crypto & Blockchain",
    "Oil & Gas Exploration": "Oil & Gas",
    "Oil & Gas E&P": "Oil & Gas",
    "Oil Services": "Oil & Gas Equipment",
    "Regional Banks": "Banks",
    "Banking": "Banks",
    "Sports Betting & iGaming": "Gambling",
    "Asset Managers": "Asset Management",
    "Medical Equipment": "Medical Devices",
    "Medical Technology": "Medical Devices",
    "Agribusiness": "Agriculture",
}

# Overly generic / filler tags stripped from curated themes
GENERIC_FILLER_THEMES: set[str] = {
    "Growth Stocks",
    "Disruptive Innovation",
    "Gen Z & Millennial Trends",
    "Emerging Markets",
    "Treasuries & Rates",
    "Shell Companies",
}

# Curated market-driving themes allowed to coexist even when matching an industry name
CURATED_THEME_ALLOWLIST: set[str] = {
    "Aerospace & Defense",
    "Agriculture",
    "Airlines",
    "Aluminum",
    "Artificial Intelligence",
    "Banks",
    "Biotech",
    "Bitcoin Miners",
    "Cannabis",
    "China Internet",
    "Clean Energy",
    "Cloud",
    "Communication Equipment",
    "Computer Hardware",
    "Copper & Copper Miners",
    "Crypto & Blockchain",
    "Cybersecurity",
    "Data Centers",
    "Drones & eVTOL",
    "E-Commerce",
    "Energy",
    "EV & Autonomous",
    "Fintech & Payments",
    "Gambling",
    "Gaming & eSports",
    "Genomics",
    "Gold & Gold Miners",
    "Homebuilders",
    "Internet",
    "Lithium & Batteries",
    "Managed Care",
    "Marine Shipping",
    "Medical Devices",
    "Memory",
    "Metals & Mining",
    "Oil & Gas",
    "Oil & Gas Equipment",
    "Pharma",
    "Photonics",
    "Psychedelics",
    "Quantum Computing",
    "Rare Earths",
    "Retail",
    "Robotics",
    "Semiconductors",
    "Silver & Silver Miners",
    "Social Media",
    "Software",
    "Software - Infrastructure",
    "Solar",
    "Space & Satellites",
    "Steel",
    "Transportation",
    "Uranium & Nuclear",
}

# Deterministic rollup from verified 1-to-1 Yahoo Finance Industries into their parent Themes
# (fixes Top-10-ETF-holdings truncation without introducing automated keyword hallucinations).
INDUSTRY_TO_THEME_ROLLUP: dict[str, list[str]] = {
    "Apparel Retail": ["Retail"],
    "Department Stores": ["Retail"],
    "Discount Stores": ["Retail"],
    "Specialty Retail": ["Retail"],
    "Home Improvement Retail": ["Retail"],
    "Footwear & Accessories": ["Retail"],
    "Grocery Stores": ["Retail"],
    "Luxury Goods": ["Retail"],
    "Internet Retail": ["Retail", "E-Commerce"],
    "Semiconductors": ["Semiconductors"],
    "Semiconductor Equipment & Materials": ["Semiconductors"],
    "Biotechnology": ["Biotech"],
    "Drug Manufacturers - General": ["Pharma"],
    "Drug Manufacturers - Specialty & Generic": ["Pharma"],
    "Banks - Regional": ["Banks"],
    "Banks - Diversified": ["Banks"],
    "Software - Application": ["Software"],
    "Software - Infrastructure": ["Software", "Software - Infrastructure"],
    "Aerospace & Defense": ["Aerospace & Defense"],
    "Medical Devices": ["Medical Devices"],
    "Medical Instruments & Supplies": ["Medical Devices"],
    "Oil & Gas E&P": ["Oil & Gas"],
    "Oil & Gas Integrated": ["Oil & Gas"],
    "Oil & Gas Midstream": ["Oil & Gas"],
    "Oil & Gas Refining & Marketing": ["Oil & Gas"],
    "Oil & Gas Equipment & Services": ["Oil & Gas Equipment"],
    "Oil & Gas Drilling": ["Oil & Gas Equipment"],
    "Railroads": ["Transportation"],
    "Trucking": ["Transportation"],
    "Integrated Freight & Logistics": ["Transportation"],
    "Airlines": ["Airlines", "Transportation"],
    "Marine Shipping": ["Marine Shipping", "Transportation"],
    "Gold": ["Gold & Gold Miners"],
    "Silver": ["Silver & Silver Miners"],
    "Copper": ["Copper & Copper Miners"],
    "Steel": ["Steel"],
    "Aluminum": ["Aluminum"],
    "Residential Construction": ["Homebuilders"],
    "Building Products & Equipment": ["Homebuilders"],
    "Asset Management": ["Asset Management"],
    "Gambling": ["Gambling"],
    "Resorts & Casinos": ["Gambling"],
    "Healthcare Plans": ["Managed Care"],
    "Computer Hardware": ["Computer Hardware"],
    "Communication Equipment": ["Communication Equipment"],
    "Agricultural Inputs": ["Agriculture"],
    "Farm Products": ["Agriculture"],
    "Solar": ["Solar"],
    "Uranium": ["Uranium & Nuclear"],
}

# High-conviction curated peer additions ensuring flagship leaders are never missing from key themes
CURATED_THEME_ADDITIONS: dict[str, list[str]] = {
    "COIN": ["Crypto & Blockchain"],
    "CLSK": ["Crypto & Blockchain", "Bitcoin Miners"],
    "BTDR": ["Crypto & Blockchain", "Bitcoin Miners"],
    "WDC": ["Memory", "Data Centers"],
    "DLR": ["Data Centers"],
    "EQIX": ["Data Centers"],
    "GEV": ["Data Centers", "Uranium & Nuclear"],
    "APP": ["Artificial Intelligence"],
    "ANET": ["Data Centers"],
    "AVGO": ["Data Centers"],
    "ALAB": ["Data Centers", "Semiconductors"],
}

# Manual 1-to-1 industry overrides (take precedence over Yahoo Finance classifications)
INDUSTRY_OVERRIDES: dict[str, str] = {
    "SN": "Household & Personal Products",
}

_SECTOR: dict[str, str] | None = None
_SYMS_BY_SECTOR: dict[str, set[str]] | None = None
_THEMES_BY_SYM: dict[str, list[str]] | None = None
_SYMS_BY_THEME: dict[str, set[str]] | None = None
_RAW_INDUSTRIES: set[str] | None = None
_ETF_SET: set[str] | None = None


def _is_non_stock_artifact(sym: str) -> bool:
    if not sym:
        return True
    if "=" in sym:
        return True
    if len(sym) == 5 and sym.endswith("XXX"):
        return True
    return bool(_ETF_SET and sym in _ETF_SET)


def is_etf(sym: str) -> bool:
    load()
    return _key(sym) in (_ETF_SET or set())


def normalize_theme(th: str) -> str | None:
    """Canonicalizes a theme name and filters out generic filler and leaked raw accounting industries."""
    raw = (th or "").strip()
    if not raw:
        return None
    canon = THEME_ALIASES.get(raw, raw)
    if canon in GENERIC_FILLER_THEMES:
        return None
    if canon in CURATED_THEME_ALLOWLIST:
        return canon
    # Exclude pure Yahoo Finance accounting industry names that leaked into themes.csv
    if _RAW_INDUSTRIES and raw in _RAW_INDUSTRIES:
        return None
    return canon


def _key(t: str) -> str:
    return t.strip().upper().replace(".", "-")     # -> yf_symbol form, matching the scanner


def load() -> None:
    """Lazy-read label sources into the in-memory indexes (once). Missing files -> empty."""
    global _SECTOR, _SYMS_BY_SECTOR, _THEMES_BY_SYM, _SYMS_BY_THEME, _RAW_INDUSTRIES, _ETF_SET
    if _SECTOR is not None:
        return
    _SECTOR = {}
    _SYMS_BY_SECTOR = {}
    _RAW_INDUSTRIES = set()
    _ETF_SET = set(KNOWN_ETFS)

    # 0. Identify ETFs from data/universe.csv so ETFs never pollute stock peer/theme lists
    try:
        if UNIVERSE_FILE.exists():
            with UNIVERSE_FILE.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    if str(row.get("etf", "")).strip().lower() in ("true", "1", "y", "yes"):
                        s1 = _key(row.get("yf_symbol", "") or row.get("symbol", ""))
                        if s1:
                            _ETF_SET.add(s1)
    except Exception:
        pass

    # 1. Clean 1-to-1 granular Yahoo Finance Industries from industries.csv (highest priority)
    try:
        if INDUSTRIES_FILE.exists():
            with INDUSTRIES_FILE.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sym = _key(row.get("ticker", ""))
                    ind = (row.get("industry") or "").strip()
                    if sym and ind:
                        _RAW_INDUSTRIES.add(ind)
                        _SECTOR[sym] = ind
                        _SYMS_BY_SECTOR.setdefault(ind, set()).add(sym)
    except Exception:
        pass

    # 2. Granular industry from profiles.json (takes precedence over broad GICS sectors)
    broad_sector_fallbacks: list[tuple[str, str]] = []
    try:
        if PROFILES_FILE.exists():
            with PROFILES_FILE.open(encoding="utf-8", errors="replace") as f:
                prof = json.load(f)
            for raw_sym, p in prof.items():
                if not p:
                    continue
                sym = _key(raw_sym)
                ind = (p.get("industry") or "").strip()
                sec = (p.get("sector") or "").strip()
                if ind:
                    _RAW_INDUSTRIES.add(ind)
                    _SYMS_BY_SECTOR.setdefault(ind, set()).add(sym)
                    if sym not in _SECTOR:
                        _SECTOR[sym] = ind
                if sec:
                    _SYMS_BY_SECTOR.setdefault(sec, set()).add(sym)
                    broad_sector_fallbacks.append((sym, sec))
    except Exception:
        pass

    # 3. Detailed sector / industry mappings from ticker_group_membership.csv
    try:
        if TICKER_GROUP_MEMBERSHIP_FILE.exists():
            with TICKER_GROUP_MEMBERSHIP_FILE.open(encoding="utf-8", errors="replace") as f:
                for row in csv.DictReader(f):
                    sym = _key(row.get("ticker", ""))
                    grp = (row.get("group") or "").strip()
                    kind = (row.get("kind") or "").strip().lower()
                    if sym and grp and kind == "sector":
                        _SYMS_BY_SECTOR.setdefault(grp, set()).add(sym)
                        if sym not in _SECTOR:
                            _SECTOR[sym] = grp
    except Exception:
        pass

    # 4. Base sectors from sectors.csv (fallback when no granular industry was found)
    try:
        with SECTORS_FILE.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sym, sec = _key(row.get("ticker", "")), (row.get("sector") or "").strip()
                if sym and sec:
                    _SYMS_BY_SECTOR.setdefault(sec, set()).add(sym)
                    if sym not in _SECTOR:
                        _SECTOR[sym] = sec
    except FileNotFoundError:
        pass

    # 5. Broad GICS sector fallback from profiles.json
    for sym, sec in broad_sector_fallbacks:
        if sym not in _SECTOR:
            _SECTOR[sym] = sec

    # 6. Manual industry overrides (take precedence over Yahoo Finance classifications)
    for raw_sym, target_ind in INDUSTRY_OVERRIDES.items():
        sym = _key(raw_sym)
        prev_ind = _SECTOR.get(sym)
        if prev_ind and prev_ind != target_ind and prev_ind in _SYMS_BY_SECTOR:
            _SYMS_BY_SECTOR[prev_ind].discard(sym)
        _SECTOR[sym] = target_ind
        _RAW_INDUSTRIES.add(target_ind)
        _SYMS_BY_SECTOR.setdefault(target_ind, set()).add(sym)

    # Load curated stock themes strictly from themes.csv (excluding ETFs, money-market artifacts,
    # and noisy automated rows from ticker_group_membership.csv).
    _THEMES_BY_SYM, _SYMS_BY_THEME = {}, {}
    try:
        with THEMES_FILE.open(encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                sym = _key(row.get("ticker", ""))
                th = normalize_theme(row.get("theme") or "")
                if not sym or not th or _is_non_stock_artifact(sym):
                    continue
                _SYMS_BY_THEME.setdefault(th, set()).add(sym)
                lst = _THEMES_BY_SYM.setdefault(sym, [])
                if th not in lst:
                    lst.append(th)
    except FileNotFoundError:
        pass

    # Deterministic industry -> parent theme rollup (ensures full coverage of Retail, Semis,
    # Pharma, Banks, Software, Biotech, Defense, Miners, etc. without keyword hallucinations)
    for sym, ind in (_SECTOR or {}).items():
        if not ind or _is_non_stock_artifact(sym):
            continue
        for raw_th in INDUSTRY_TO_THEME_ROLLUP.get(ind, ()):
            th = normalize_theme(raw_th)
            if not th:
                continue
            _SYMS_BY_THEME.setdefault(th, set()).add(sym)
            lst = _THEMES_BY_SYM.setdefault(sym, [])
            if th not in lst:
                lst.append(th)

    # Apply high-conviction curated leader additions
    for raw_sym, add_themes in CURATED_THEME_ADDITIONS.items():
        sym = _key(raw_sym)
        if _is_non_stock_artifact(sym):
            continue
        for raw_th in add_themes:
            th = normalize_theme(raw_th)
            if not th:
                continue
            _SYMS_BY_THEME.setdefault(th, set()).add(sym)
            lst = _THEMES_BY_SYM.setdefault(sym, [])
            if th not in lst:
                lst.append(th)

    # Drop single-ticker / empty ghost themes (need at least 2 real stocks to form a peer group)
    ghost_themes = [th for th, syms in _SYMS_BY_THEME.items() if len(syms) < 2]
    for th in ghost_themes:
        syms = _SYMS_BY_THEME.pop(th, set())
        for sym in syms:
            lst = _THEMES_BY_SYM.get(sym)
            if lst and th in lst:
                lst.remove(th)
                if not lst:
                    _THEMES_BY_SYM.pop(sym, None)

    for lst in _THEMES_BY_SYM.values():
        lst.sort()                                  # stable display order


def reload() -> None:
    """Drop the caches so the next lookup re-reads the CSVs (after an edit / re-seed)."""
    global _SECTOR, _SYMS_BY_SECTOR, _THEMES_BY_SYM, _SYMS_BY_THEME, _RAW_INDUSTRIES, _ETF_SET
    _SECTOR = None
    _SYMS_BY_SECTOR = None
    _THEMES_BY_SYM = None
    _SYMS_BY_THEME = None
    _RAW_INDUSTRIES = None
    _ETF_SET = None
    load()


def sig() -> str:
    """Cheap signature of the label CSVs (mtime+size) for cache keys — changes whenever sectors/themes are
    edited, so theme-membership-dependent caches (e.g. the group-score leaderboard) recompute after an edit
    instead of serving stale scores. Missing file -> '-'."""
    parts = []
    for f in (INDUSTRIES_FILE, SECTORS_FILE, THEMES_FILE, TICKER_GROUP_MEMBERSHIP_FILE):
        try:
            st = f.stat()
            parts.append(f"{int(st.st_mtime)}:{st.st_size}")
        except FileNotFoundError:
            parts.append("-")
    return "|".join(parts)


def sector(sym: str):
    load()
    return _SECTOR.get(_key(sym))


def themes(sym: str) -> list[str]:
    load()
    return _THEMES_BY_SYM.get(_key(sym), [])


def tickers_in_theme(theme: str) -> set[str]:
    load()
    if not theme:
        return set()
    canon = THEME_ALIASES.get(theme.strip(), theme.strip())
    target = canon.lower()
    out = set((_SYMS_BY_THEME or {}).get(canon, set()))
    for k, syms in (_SYMS_BY_THEME or {}).items():
        if k.lower() == target:
            out |= syms
    return out


def all_themes() -> list[str]:
    load()
    return sorted(_SYMS_BY_THEME or {})


def tickers_in_sector(sec_name: str) -> set[str]:
    load()
    if not sec_name:
        return set()
    target = sec_name.strip().lower()
    out = set((_SYMS_BY_SECTOR or {}).get(sec_name, set()))
    for k, syms in (_SYMS_BY_SECTOR or {}).items():
        if k.lower() == target:
            out |= syms
    if not out:
        for sym, sec in (_SECTOR or {}).items():
            if sec and sec.lower() == target:
                out.add(sym)
    return out


def all_sectors() -> list[str]:
    load()
    return sorted(_SYMS_BY_SECTOR or {})


# proxy ETF per theme (first entry of build_labels.THEME_ETFS) — chartable stand-in for the
# basket on the rotation quadrant / map cards
THEME_ETF = {
    "Artificial Intelligence": "AIQ", "Robotics": "BOTZ", "Semiconductors": "SMH",
    "Cloud": "CLOU", "Internet": "FDN", "Online Retail": "IBUY", "E-Commerce": "IBUY", "Memory": "DRAM",
    "Quantum Computing": "QTUM", "Disruptive Innovation": "ARKK", "Biotech": "BBH",
    "Genomics": "ARKG", "Pharma": "PPH", "Medical Devices": "IHI",
    "Crypto & Blockchain": "BLOK", "Bitcoin Miners": "WGMI", "Gaming & eSports": "ESPO",
    "EV & Autonomous": "DRIV", "Lithium & Batteries": "LIT", "Clean Energy": "PBW",
    "Solar": "TAN", "Uranium & Nuclear": "NLR", "Aerospace & Defense": "ITA",
    "Space & Satellites": "UFO", "Data Centers": "DTCR",
    "Software": "IGV", "Software - Infrastructure": "IGV",
    "Retail": "XRT", "China Internet": "KWEB", "Social Media": "SOCL",
    "Gambling": "BETZ", "Steel": "SLX", "Managed Care": "IHF",
    "Gold Miners": "GDX", "Gold & Gold Miners": "GDX",
    "Silver & Silver Miners": "SIL",
    "Copper Miners": "COPX", "Copper & Copper Miners": "COPX", "Rare Earths": "REMX",
    "Metals & Mining": "XME", "Agriculture": "MOO",
    "Oil Services": "OIH", "Oil & Gas Equipment": "OIH",
    "Oil & Gas E&P": "XOP", "Oil & Gas": "XOP", "Energy": "IXC", "Homebuilders": "ITB", "Airlines": "JETS",
    "Transportation": "IYT", "Banks": "KBE", "Cannabis": "MSOS", "Cybersecurity": "CIBR",
}


def theme_etf(theme: str) -> str | None:
    return THEME_ETF.get(theme)


# SPDR sector membership: sectors.csv stores yfinance INDUSTRY names, so the 11 SPDR sectors
# are resolved by industry keyword (first match wins; substring, case-insensitive)
SPDR_INDUSTRY = {
    "XLK": ["software", "semiconductor", "technology", "information technology", "computer hardware",
            "consumer electronics", "electronic component", "electronics & computer",
            "scientific & technical", "communication equipment", "solar"],
    "XLC": ["internet content", "telecom", "entertainment", "gaming & multimedia",
            "advertising", "broadcasting", "publishing"],
    "XLY": ["consumer cyclical", "internet retail", "specialty retail", "auto", "restaurant", "apparel", "footwear",
            "residential construction", "travel", "resorts", "lodging", "leisure", "gambling",
            "recreational", "furnishing", "department store", "home improvement", "luxury",
            "personal services", "textile", "packaging"],
    "XLP": ["grocery", "discount store", "packaged food", "beverage", "confectioner",
            "farm products", "household & personal", "food distribution", "tobacco",
            "education"],
    "XLE": ["oil & gas", "oil services", "uranium", "coal", "energy"],
    "XLF": ["bank", "insurance", "capital markets", "asset management", "credit services",
            "financial", "mortgage", "shell companies"],
    "XLV": ["biotech", "drug manufacturer", "medical", "diagnostics", "health", "pharmaceutical"],
    "XLI": ["aerospace", "airline", "railroad", "trucking", "farm & heavy", "engineering",
            "building products", "electrical equipment", "industrial", "freight", "marine",
            "rental & leasing", "security & protection", "business services", "staffing",
            "waste", "conglomerate", "consulting", "metal fabrication", "pollution",
            "tools & accessories", "airports", "infrastructure"],
    "XLB": ["chemical", "gold", "silver", "copper", "aluminum", "steel", "agricultural inputs",
            "building materials", "lumber", "metals & mining", "precious metals", "paper"],
    "XLRE": ["reit", "real estate"],
    "XLU": ["utilities", "utility"],
}


def spdr_of(industry: str | None) -> str | None:
    if not industry:
        return None
    low = industry.lower()
    for etf, kws in SPDR_INDUSTRY.items():
        if any(k in low for k in kws):
            return etf
    return None


def spdr_members(etf: str, universe) -> list[str]:
    """Symbols in `universe` (iterable) whose industry maps to the SPDR sector `etf`."""
    load()
    return [s for s in universe if spdr_of(_SECTOR.get(_key(s)))== etf]
