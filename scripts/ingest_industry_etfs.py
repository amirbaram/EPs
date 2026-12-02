#!/usr/bin/env python3
"""ingest_industry_etfs.py — Ingests the 44 primary institutional industry & thematic ETFs
into data/bars/, data/bars_w/, data/universe.csv, and labels for full multi-app support.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
import datastore

INDUSTRY_ETFS = [
    {"symbol": "IGF", "name": "iShares Global Infrastructure ETF", "category": "Infrastructure", "focus": "Global Infrastructure Assets", "sector": "Infrastructure", "theme": "Global Infrastructure"},
    {"symbol": "PHO", "name": "Invesco Water Resources ETF", "category": "Clean Tech & Resources", "focus": "Water Purification & Infrastructure", "sector": "Utilities - Regulated Water", "theme": "Water Resources"},
    {"symbol": "USO", "name": "United States Oil Fund", "category": "Commodity", "focus": "Crude Oil", "sector": "Energy", "theme": "Crude Oil"},
    {"symbol": "FCG", "name": "First Trust Natural Gas ETF", "category": "Energy & Resources", "focus": "Natural Gas E&P", "sector": "Oil & Gas E&P", "theme": "Natural Gas"},
    {"symbol": "WCLD", "name": "WisdomTree Cloud Computing Fund", "category": "Technology", "focus": "Cloud Tech", "sector": "Software - Infrastructure", "theme": "Cloud Computing"},
    {"symbol": "IHI", "name": "iShares U.S. Medical Devices ETF", "category": "Healthcare", "focus": "Med-Tech & Surgical Equipment", "sector": "Medical Devices", "theme": "Medical Technology"},
    {"symbol": "XSW", "name": "SPDR S&P Software & Services ETF", "category": "Technology", "focus": "Software (Equal-Weight)", "sector": "Software - Application", "theme": "Enterprise Software"},
    {"symbol": "BUG", "name": "Global X Cybersecurity ETF", "category": "Technology", "focus": "Pure Cybersecurity Software", "sector": "Software - Infrastructure", "theme": "Cybersecurity"},
    {"symbol": "TLT", "name": "iShares 20+ Year Treasury Bond ETF", "category": "Fixed Income / Macro", "focus": "20+ Year Treasury Bonds", "sector": "Bonds", "theme": "Treasuries & Rates"},
    {"symbol": "CLOU", "name": "Global X Cloud Computing ETF", "category": "Technology", "focus": "Cloud Infrastructure & SaaS", "sector": "Software - Infrastructure", "theme": "Cloud Computing"},
    {"symbol": "IHF", "name": "iShares U.S. Healthcare Providers ETF", "category": "Healthcare", "focus": "Health Care Providers", "sector": "Healthcare Plans", "theme": "Healthcare Providers"},
    {"symbol": "PBJ", "name": "Invesco Dynamic Food & Beverage ETF", "category": "Consumer", "focus": "Food & Beverage", "sector": "Packaged Foods", "theme": "Food & Beverage"},
    {"symbol": "XHS", "name": "SPDR S&P Health Care Services ETF", "category": "Healthcare", "focus": "Healthcare Facilities & Services", "sector": "Medical Care Facilities", "theme": "Healthcare Services"},
    {"symbol": "OIH", "name": "VanEck Oil Services ETF", "category": "Energy", "focus": "Large-Cap Oil Services", "sector": "Oil & Gas Equipment & Services", "theme": "Oil Services"},
    {"symbol": "SCHH", "name": "Schwab U.S. REIT ETF", "category": "Real Estate", "focus": "U.S. REITs", "sector": "Real Estate", "theme": "REITs"},
    {"symbol": "ITB", "name": "iShares U.S. Home Construction ETF", "category": "Housing & Industrials", "focus": "Homebuilders", "sector": "Residential Construction", "theme": "Homebuilders"},
    {"symbol": "KRE", "name": "SPDR S&P Regional Banking ETF", "category": "Financials", "focus": "Regional Banks", "sector": "Banks - Regional", "theme": "Regional Banks"},
    {"symbol": "XOP", "name": "SPDR S&P Oil & Gas Exploration & Production ETF", "category": "Energy", "focus": "Oil & Gas E&P", "sector": "Oil & Gas E&P", "theme": "Oil & Gas Exploration"},
    {"symbol": "XHE", "name": "SPDR S&P Health Care Equipment ETF", "category": "Healthcare", "focus": "Health Devices", "sector": "Medical Devices", "theme": "Medical Equipment"},
    {"symbol": "KBE", "name": "SPDR S&P Bank ETF", "category": "Financials", "focus": "Large-cap Banking", "sector": "Banks - Diversified", "theme": "Banking"},
    {"symbol": "XRT", "name": "SPDR S&P Retail ETF", "category": "Consumer", "focus": "Retail", "sector": "Specialty Retail", "theme": "Consumer Retail"},
    {"symbol": "IBUY", "name": "Amplify Online Retail ETF", "category": "Consumer & Tech", "focus": "Global E-commerce", "sector": "Internet Retail", "theme": "E-Commerce"},
    {"symbol": "KIE", "name": "SPDR S&P Insurance ETF", "category": "Financials", "focus": "Insurance", "sector": "Insurance - Diversified", "theme": "Insurance"},
    {"symbol": "PPH", "name": "VanEck Pharmaceutical ETF", "category": "Healthcare", "focus": "Large-Cap Pharmaceutical", "sector": "Drug Manufacturers - General", "theme": "Pharmaceuticals"},
    {"symbol": "PEJ", "name": "Invesco Dynamic Leisure and Entertainment ETF", "category": "Consumer", "focus": "Leisure & Travel", "sector": "Leisure", "theme": "Travel & Leisure"},
    {"symbol": "BETZ", "name": "Roundhill Sports Betting & iGaming ETF", "category": "Consumer & Tech", "focus": "Sports Betting & iGaming", "sector": "Gambling", "theme": "Sports Betting & iGaming"},
    {"symbol": "IPAY", "name": "Amplify Mobile Payments ETF", "category": "Fintech & Payments", "focus": "Digital Payments & Fintech", "sector": "Information Technology Services", "theme": "Fintech & Payments"},
    {"symbol": "EWZ", "name": "iShares MSCI Brazil ETF", "category": "International", "focus": "Brazilian Equities", "sector": "International Equities", "theme": "Emerging Markets"},
    {"symbol": "XHB", "name": "SPDR S&P Homebuilders ETF", "category": "Housing & Industrials", "focus": "Homebuilders (Equal-Weight)", "sector": "Residential Construction", "theme": "Homebuilders"},
    {"symbol": "SHLD", "name": "Global X Defense Tech ETF", "category": "Industrials & Tech", "focus": "Global Defense Tech", "sector": "Aerospace & Defense", "theme": "Defense & Aerospace"},
    {"symbol": "PBE", "name": "Invesco Dynamic Biotechnology & Genome ETF", "category": "Healthcare", "focus": "Dynamic Biotech", "sector": "Biotechnology", "theme": "Biotechnology"},
    {"symbol": "IGV", "name": "iShares Expanded Tech-Software Sector ETF", "category": "Technology", "focus": "US Tech/Software", "sector": "Software - Infrastructure", "theme": "Enterprise Software"},
    {"symbol": "CIBR", "name": "First Trust NASDAQ Cybersecurity ETF", "category": "Technology", "focus": "Cybersecurity Software & Infra", "sector": "Software - Infrastructure", "theme": "Cybersecurity"},
    {"symbol": "ILF", "name": "iShares Latin America 40 ETF", "category": "International", "focus": "Latin America 40", "sector": "International Equities", "theme": "Latin America"},
    {"symbol": "IBB", "name": "iShares Biotechnology ETF", "category": "Healthcare", "focus": "Biotech Megacap", "sector": "Biotechnology", "theme": "Biotechnology"},
    {"symbol": "AMLP", "name": "ALPS Alerian MLP ETF", "category": "Energy & Infrastructure", "focus": "Energy MLPs & Pipelines", "sector": "Oil & Gas Midstream", "theme": "Energy Infrastructure"},
    {"symbol": "FFTY", "name": "Innovator IBD 50 ETF", "category": "Growth Leadership", "focus": "IBD 50 Growth Momentum", "sector": "Growth Leaders", "theme": "Momentum Leadership"},
    {"symbol": "XES", "name": "SPDR S&P Oil & Gas Equipment & Services ETF", "category": "Energy", "focus": "Oil & Gas Equip & Services", "sector": "Oil & Gas Equipment & Services", "theme": "Oil Services"},
    {"symbol": "GENZ", "name": "VanEck Video Gaming and eSports ETF", "category": "Consumer & Tech", "focus": "Global Gaming & Casinos", "sector": "Electronic Gaming & Multimedia", "theme": "Gaming & eSports"},
    {"symbol": "KCE", "name": "SPDR S&P Capital Markets ETF", "category": "Financials", "focus": "Capital Markets & Financial Services", "sector": "Capital Markets", "theme": "Financial Services"},
    {"symbol": "UFO", "name": "Procure Space ETF", "category": "Industrials & Tech", "focus": "Space Industry", "sector": "Aerospace & Defense", "theme": "Space Economy"},
    {"symbol": "MOO", "name": "VanEck Agribusiness ETF", "category": "Agriculture & Resources", "focus": "Global Agricultural Producers", "sector": "Agricultural Inputs", "theme": "Agribusiness"},
    {"symbol": "ARKG", "name": "ARK Genomic Revolution ETF", "category": "Healthcare & Innovation", "focus": "ARK Genomics", "sector": "Biotechnology", "theme": "Genomics"},
    {"symbol": "IYT", "name": "iShares U.S. Transportation ETF", "category": "Industrials", "focus": "Transportation", "sector": "Integrated Freight & Logistics", "theme": "Transportation"},
]


def run():
    symbols = [x["symbol"] for x in INDUSTRY_ETFS]
    meta_by_sym = {x["symbol"]: x for x in INDUSTRY_ETFS}

    print(f"1. Downloading 10-year daily historical bars for {len(symbols)} ETFs via yfinance...")
    data = yf.download(symbols, period="10y", interval="1d", auto_adjust=True, progress=False, group_by="ticker")

    saved_count = 0
    for sym in symbols:
        try:
            sub = data[sym] if len(symbols) > 1 else data
            sub = sub.dropna(subset=["Close"]).copy()
            if sub.empty or len(sub) < 10:
                print(f"  Warning: insufficient data for {sym}")
                continue
            df = pd.DataFrame(index=pd.to_datetime(sub.index).tz_localize(None))
            df.index.name = "date"
            df["open"] = sub["Open"].astype(float)
            df["high"] = sub["High"].astype(float)
            df["low"] = sub["Low"].astype(float)
            df["close"] = sub["Close"].astype(float)
            df["volume"] = sub["Volume"].fillna(0.0).astype(float)
            df = df.sort_index()

            out_path = config.BARS_DIR / f"{sym}.parquet"
            datastore._write(df, out_path)
            saved_count += 1
        except Exception as e:
            print(f"  Error processing {sym}: {e}")

    print(f"  Saved {saved_count}/{len(symbols)} ETF bar files to {config.BARS_DIR}.")

    print("2. Building weekly bars for the 44 ETFs...")
    datastore.build_weekly(symbols)

    print("3. Updating data/universe.csv...")
    udf = pd.read_csv(config.UNIVERSE_FILE)
    existing_syms = set(udf["symbol"].astype(str))

    new_rows = []
    for item in INDUSTRY_ETFS:
        sym = item["symbol"]
        if sym not in existing_syms:
            new_rows.append({
                "symbol": sym,
                "name": item["name"],
                "marketcap": 1_000_000_000,
                "sector": item["sector"],
                "industry": item["focus"],
                "country": "US",
                "etf": True,
            })
            existing_syms.add(sym)

    if new_rows:
        new_df = pd.DataFrame(new_rows)
        for col in udf.columns:
            if col not in new_df.columns:
                new_df[col] = None
        udf = pd.concat([udf, new_df[udf.columns]], ignore_index=True)
        udf.to_csv(config.UNIVERSE_FILE, index=False)
        print(f"  Added {len(new_rows)} ETFs to {config.UNIVERSE_FILE}.")
    else:
        print(f"  All ETFs already present in {config.UNIVERSE_FILE}.")

    print("4. Updating data/sectors.csv and data/themes.csv...")
    sectors_file = config.DATA_DIR / "sectors.csv"
    themes_file = config.DATA_DIR / "themes.csv"

    sec_rows = []
    if sectors_file.exists():
        with open(sectors_file, "r", encoding="utf-8") as f:
            sec_rows = list(csv.DictReader(f))
    existing_sec_syms = {r.get("ticker") for r in sec_rows}
    for item in INDUSTRY_ETFS:
        if item["symbol"] not in existing_sec_syms:
            sec_rows.append({"ticker": item["symbol"], "sector": item["sector"]})
            existing_sec_syms.add(item["symbol"])
    with open(sectors_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ticker", "sector"])
        writer.writeheader()
        writer.writerows(sec_rows)

    thm_rows = []
    if themes_file.exists():
        with open(themes_file, "r", encoding="utf-8") as f:
            thm_rows = list(csv.DictReader(f))
    existing_thm_pairs = {(r.get("ticker"), r.get("theme")) for r in thm_rows}
    for item in INDUSTRY_ETFS:
        pair = (item["symbol"], item["theme"])
        if pair not in existing_thm_pairs:
            thm_rows.append({"ticker": item["symbol"], "theme": item["theme"]})
            existing_thm_pairs.add(pair)
    with open(themes_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["ticker", "theme"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(thm_rows)

    print("5. Successfully finished ingesting all 44 industry & thematic ETFs!")


if __name__ == "__main__":
    run()
