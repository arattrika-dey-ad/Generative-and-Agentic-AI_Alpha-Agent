"""
Pulls recent news headlines for the AlphaAgent stock basket via GDELT's
public DOC 2.0 API (https://api.gdeltproject.org/api/v2/doc/doc) -- no API
key required -- and saves them to data/raw/news/gdelt_headlines.csv.

Date range: last 12 months (2025-07-01 to 2026-06-30), one query per
ticker (not per-quarter as originally scoped). GDELT's real throttling is
far stricter than its own docs state -- empirically, requests needed to be
spaced by roughly two minutes apart to succeed, not the ~5 seconds its own
429 message claims. A 4-quarter-per-ticker plan (32 requests) would have
made this pull impractically slow; one request per ticker (8 total, each
still capped at GDELT's 250-record max) is the practical tradeoff.

Never fabricates data: a ticker that fails after all retries is logged
and skipped in the summary, not backfilled with placeholder articles.

Output schema (data/raw/news/gdelt_headlines.csv):
    ticker        : AlphaAgent basket ticker, e.g. "RELIANCE.NS"
    query         : company name string sent to GDELT
    seendate      : GDELT's article discovery timestamp (UTC, GDELT format)
    title         : article headline
    url           : article URL
    domain        : source domain, e.g. "moneycontrol.com"
    sourcecountry : GDELT-assigned source country
    language      : GDELT-assigned language

Raw output is not deduplicated by URL -- that happens in the processed
(nlp/preprocess.py) stage so the raw pull stays a faithful record of what
GDELT actually returned.
"""

import json
import time
from pathlib import Path

import pandas as pd
import requests

RAW_DIR = Path(__file__).resolve().parent / "raw" / "news"

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

TICKER_QUERIES = {
    "RELIANCE.NS": "Reliance Industries",
    "TCS.NS": "Tata Consultancy Services",
    "INFY.NS": "Infosys",
    "HDFCBANK.NS": "HDFC Bank",
    "SUNPHARMA.NS": "Sun Pharmaceutical",
    "MARUTI.NS": "Maruti Suzuki",
    "PIIND.NS": "PI Industries",
    "TATAPOWER.NS": "Tata Power",
}

START_DATETIME = "20250701000000"
END_DATETIME = "20260630235959"
MAX_RECORDS = 250

# Escalating backoff (seconds) between retries -- observed empirically that
# GDELT's real throttling window is much longer than its own error message
# ("one every 5 seconds") suggests.
BACKOFFS = [10, 20, 40, 80, 120]


def fetch_ticker(ticker: str, company: str) -> list[dict]:
    params = {
        "query": f'"{company}" sourcelang:eng',
        "mode": "artlist",
        "format": "json",
        "maxrecords": MAX_RECORDS,
        "startdatetime": START_DATETIME,
        "enddatetime": END_DATETIME,
    }

    for attempt, backoff in enumerate([0] + BACKOFFS, start=1):
        if backoff:
            print(f"[ingest_news] {ticker}: attempt {attempt} -- waiting {backoff}s (rate-limit backoff)")
            time.sleep(backoff)
        try:
            r = requests.get(GDELT_URL, params=params, headers=HEADERS, timeout=30)
        except requests.RequestException as exc:
            print(f"[ingest_news] {ticker}: attempt {attempt} FAILED (exception): {exc}")
            continue

        if r.status_code == 200:
            try:
                data = r.json()
            except json.JSONDecodeError:
                print(f"[ingest_news] {ticker}: attempt {attempt} FAILED (non-JSON response despite status 200)")
                continue
            articles = data.get("articles", [])
            print(f"[ingest_news] {ticker}: OK on attempt {attempt} -- {len(articles)} articles")
            return articles
        else:
            print(f"[ingest_news] {ticker}: attempt {attempt} FAILED (status {r.status_code}): {r.text[:150]!r}")

    print(f"[ingest_news] {ticker}: FAILED after {len(BACKOFFS) + 1} attempts -- "
          f"skipping, no articles fabricated for this ticker")
    return []


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    succeeded, failed = [], []
    for ticker, company in TICKER_QUERIES.items():
        articles = fetch_ticker(ticker, company)
        if articles:
            succeeded.append(ticker)
        else:
            failed.append(ticker)
        for a in articles:
            rows.append({
                "ticker": ticker,
                "query": company,
                "seendate": a.get("seendate"),
                "title": a.get("title"),
                "url": a.get("url"),
                "domain": a.get("domain"),
                "sourcecountry": a.get("sourcecountry"),
                "language": a.get("language"),
            })

    df = pd.DataFrame(rows)
    out_path = RAW_DIR / "gdelt_headlines.csv"
    df.to_csv(out_path, index=False)

    print(f"\n[ingest_news] Summary")
    print(f"  Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"  FAILED ({len(failed)}): {failed} -- no articles fabricated for these")
    print(f"  Total rows saved: {len(df)} -> {out_path}")

    if not df.empty:
        print(f"\n[ingest_news] Top source domains by article count:")
        print(df["domain"].value_counts().head(15).to_string())


if __name__ == "__main__":
    main()
