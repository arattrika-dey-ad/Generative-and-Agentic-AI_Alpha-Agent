"""
Downloads historical daily OHLCV price data for the AlphaAgent stock basket via
yfinance and saves one raw CSV per ticker to data/raw/prices/.

Output schema (one file per ticker, e.g. data/raw/prices/RELIANCE.NS.csv),
indexed by Date:
    Open    : split/dividend-adjusted opening price (INR)
    High    : adjusted intraday high (INR)
    Low     : adjusted intraday low (INR)
    Close   : adjusted closing price (INR)
    Volume  : shares traded

Prices are pulled with auto_adjust=True so a stock split or dividend doesn't
show up as a fake overnight price drop in the Close series — that would
corrupt the next-day direction labels used in Phase 1 modeling.

This script never fabricates data. If yfinance returns nothing for a ticker
(delisted, bad symbol, network failure), that ticker is skipped and reported
in the summary — it is not silently filled in or interpolated.
"""

import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "SUNPHARMA.NS",
    "MARUTI.NS",
    "PIIND.NS",
    "TATAPOWER.NS",
]

START_DATE = "2021-07-01"
END_DATE = "2026-07-01"  # yfinance end date is exclusive; this includes 2026-06-30

RAW_DIR = Path(__file__).resolve().parent / "raw" / "prices"


def fetch_ticker(ticker: str) -> pd.DataFrame | None:
    """Download adjusted OHLCV history for a single ticker. Returns None on failure."""
    try:
        df = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        print(f"[ingest_prices] FAILED to download {ticker}: {exc}")
        return None

    if df.empty:
        print(f"[ingest_prices] No data returned for {ticker} (possibly delisted or invalid symbol)")
        return None

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.index.name = "Date"
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    succeeded, failed = [], []
    for ticker in TICKERS:
        df = fetch_ticker(ticker)
        if df is None:
            failed.append(ticker)
            continue
        out_path = RAW_DIR / f"{ticker}.csv"
        df.to_csv(out_path)
        print(f"[ingest_prices] Saved {len(df)} rows for {ticker} -> {out_path}")
        succeeded.append(ticker)

    print("\n[ingest_prices] Summary")
    print(f"  Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"  FAILED ({len(failed)}): {failed}")
        print("  -> Do not substitute synthetic data for these. Report back and swap the ticker if needed.")

    if not succeeded:
        sys.exit(1)


if __name__ == "__main__":
    main()
