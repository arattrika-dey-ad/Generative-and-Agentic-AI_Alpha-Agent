"""
Downloads a hand-picked, individually-verified seed set of 10 SEBI
circulars (not a crawl/scrape -- each URL was found via sebi.gov.in's own
public circulars listing, which robots.txt permits, and selected for
topical diversity plus a 2022-2026 date spread) and extracts their text
via pypdf.

Each SEBI circular "detail page" (the .html URLs below) embeds the real
downloadable PDF at a `sebi_data/attachdocs/...` path rather than being the
PDF itself -- this script fetches each detail page, regex-extracts that
real PDF URL, downloads it, and extracts text.

Never silently swaps a failing circular for a replacement: if a step fails
for any circular, the specific circular and the exact reason (no PDF link
found, PDF download failed, text extraction failed/empty) is printed and
that circular is skipped. No automatic substitution -- same visibility
standard as Phase 1's missing-ticker handling.

Output:
    data/raw/sebi_circulars/<slug>.pdf         -- raw downloaded PDFs
    data/processed/filings/sebi_circulars.csv  -- extracted text + metadata
"""

import re
import time
from pathlib import Path

import pandas as pd
import requests
from pypdf import PdfReader

RAW_DIR = Path(__file__).resolve().parent / "raw" / "sebi_circulars"
PROCESSED_DIR = Path(__file__).resolve().parent / "processed" / "filings"
OUT_PATH = PROCESSED_DIR / "sebi_circulars.csv"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
}

PDF_LINK_RE = re.compile(r"sebi_data/attachdocs/[^\"'\s]+\.pdf")

CIRCULARS = [
    ("measures-equity-index-derivatives-2024",
     "https://www.sebi.gov.in/legal/circulars/oct-2024/measures-to-strengthen-equity-index-derivatives-framework-for-increased-investor-protection-and-market-stability_87208.html"),
    ("master-circular-mutual-funds-2024",
     "https://www.sebi.gov.in/legal/master-circulars/jun-2024/master-circular-for-mutual-funds_84441.html"),
    ("master-circular-surveillance-2024",
     "https://www.sebi.gov.in/legal/master-circulars/sep-2024/master-circular-on-surveillance-of-securities-market_86929.html"),
    ("master-circular-stock-exchanges-2024",
     "https://www.sebi.gov.in/legal/master-circulars/dec-2024/master-circular-for-stock-exchanges-and-clearing-corporations_90353.html"),
    ("lodr-relaxation-2026",
     "https://www.sebi.gov.in/legal/circulars/apr-2026/relaxation-from-the-applicability-of-sebi-master-circular-for-compliance-with-the-provisions-of-the-sebi-listing-obligations-and-disclosure-requirements-regulations-2015-on-non-compliance-with-the-_100787.html"),
    ("fpi-net-settlement-2026",
     "https://www.sebi.gov.in/legal/circulars/apr-2026/framework-for-net-settlement-of-funds-for-transactions-done-by-foreign-portfolio-investors-fpis-in-cash-market_101090.html"),
    ("observations-validity-relaxation-2026",
     "https://www.sebi.gov.in/legal/circulars/apr-2026/one-time-relaxation-with-respect-to-validity-of-sebi-observations_100786.html"),
    ("cyber-security-framework-2022",
     "https://www.sebi.gov.in/legal/circulars/may-2022/modification-in-cyber-security-and-cyber-resilience-framework-of-stock-exchanges-clearing-corporations-and-depositories_59085.html"),
    ("material-events-disclosure-2023",
     "https://www.sebi.gov.in/legal/circulars/jul-2023/disclosure-of-material-events-information-by-listed-entities-under-regulations-30-and-30a-of-securities-and-exchange-board-of-india-listing-obligations-and-disclosure-requirements-regulations-201-_73910.html"),
    ("brsr-core-esg-disclosures-2023",
     "https://www.sebi.gov.in/legal/circulars/jul-2023/brsr-core-framework-for-assurance-and-esg-disclosures-for-value-chain_73854.html"),
]


def find_pdf_url(detail_page_url: str) -> str | None:
    try:
        r = requests.get(detail_page_url, headers=HEADERS, timeout=20)
    except requests.RequestException as exc:
        print(f"  FAILED to fetch detail page: {exc}")
        return None
    if r.status_code != 200:
        print(f"  FAILED: detail page returned status {r.status_code}")
        return None
    match = PDF_LINK_RE.search(r.text)
    if not match:
        print(f"  FAILED: no PDF link found on detail page")
        return None
    return f"https://www.sebi.gov.in/{match.group(0)}"


def download_pdf(pdf_url: str, out_path: Path) -> bool:
    try:
        r = requests.get(pdf_url, headers=HEADERS, timeout=30)
    except requests.RequestException as exc:
        print(f"  FAILED to download PDF: {exc}")
        return False
    if r.status_code != 200 or not r.content.startswith(b"%PDF"):
        print(f"  FAILED: download did not return a valid PDF (status {r.status_code})")
        return False
    out_path.write_bytes(r.content)
    return True


def extract_text(pdf_path: Path) -> str | None:
    try:
        reader = PdfReader(str(pdf_path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as exc:
        print(f"  FAILED to extract text: {exc}")
        return None
    if not text.strip():
        print(f"  FAILED: extracted text is empty")
        return None
    return text


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    succeeded, failed = [], []

    for slug, detail_url in CIRCULARS:
        print(f"[ingest_filings] {slug}")
        pdf_url = find_pdf_url(detail_url)
        if pdf_url is None:
            failed.append((slug, "no PDF link found on detail page"))
            continue

        pdf_path = RAW_DIR / f"{slug}.pdf"
        if not download_pdf(pdf_url, pdf_path):
            failed.append((slug, "PDF download failed"))
            continue

        text = extract_text(pdf_path)
        if text is None:
            failed.append((slug, "text extraction failed/empty"))
            continue

        rows.append({
            "slug": slug,
            "detail_url": detail_url,
            "pdf_url": pdf_url,
            "n_chars": len(text),
            "text": text,
        })
        succeeded.append(slug)
        print(f"  OK -- {len(text)} characters extracted")
        time.sleep(2)  # polite delay between circulars

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False)

    print(f"\n[ingest_filings] Summary")
    print(f"  Succeeded ({len(succeeded)}): {succeeded}")
    if failed:
        print(f"  FAILED ({len(failed)}):")
        for slug, reason in failed:
            print(f"    - {slug}: {reason}")
        print(f"  No replacements substituted automatically -- review and decide next steps manually.")
    print(f"  Saved {len(df)} circulars -> {OUT_PATH}")


if __name__ == "__main__":
    main()
