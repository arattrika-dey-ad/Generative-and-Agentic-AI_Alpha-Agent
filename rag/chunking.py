"""
Chunks the SEBI circulars corpus (data/processed/filings/sebi_circulars.csv)
into retrievable units using LangChain's RecursiveCharacterTextSplitter.

Only filings get chunked -- news headlines (Phase 2) are already atomic
one-liners well under the chunk size, so chunking them would be a no-op at
best. This phase's RAG target is filings/circulars per the brief; news
feeds the Sentiment Agent via the separate Phase 2/3 pipeline.

Chunk size 800 chars / overlap 100 chars: small enough that a chunk maps to
something citable as "a specific circular/section," comfortably within
all-MiniLM-L6-v2's input limits, and scales from the smallest circular
(~2K chars, a couple chunks) to the 1.27M-char mutual funds master circular
(~1,500+ chunks) without a different code path for either. Recursive
splitting (paragraph -> line -> sentence -> word -> char fallback) handles
the real PDF-extracted text's inconsistent line breaks more robustly than
a hand-rolled regex splitter would.

Every chunk carries metadata (slug, detail_url, pdf_url, chunk_index,
n_chars) tracing it back to exactly which circular and where -- this is
what makes citation possible downstream.
"""

from pathlib import Path

import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILINGS_PATH = PROJECT_ROOT / "data" / "processed" / "filings" / "sebi_circulars.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "rag" / "chunks.csv"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def chunk_filings(filings_df: pd.DataFrame) -> pd.DataFrame:
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)

    rows = []
    for _, row in filings_df.iterrows():
        chunks = splitter.split_text(row["text"])
        for i, chunk_text in enumerate(chunks):
            rows.append({
                "slug": row["slug"],
                "detail_url": row["detail_url"],
                "pdf_url": row["pdf_url"],
                "chunk_index": i,
                "n_chars": len(chunk_text),
                "chunk_text": chunk_text,
            })
    return pd.DataFrame(rows)


def main() -> None:
    if not FILINGS_PATH.exists():
        raise FileNotFoundError(f"{FILINGS_PATH} not found -- run data/ingest_filings.py first.")

    filings_df = pd.read_csv(FILINGS_PATH)
    print(f"[chunking] Loaded {len(filings_df)} filings")

    chunks_df = chunk_filings(filings_df)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    chunks_df.to_csv(OUT_PATH, index=False)

    print(f"[chunking] Produced {len(chunks_df)} chunks -> {OUT_PATH}")

    print(f"\n[chunking] Chunks per circular:")
    print(chunks_df.groupby("slug").size().sort_values(ascending=False).to_string())

    print(f"\n[chunking] Chunk size stats (chars):")
    print(chunks_df["n_chars"].describe().to_string())

    print(f"\n[chunking] Example chunks -- smallest circular (first 2 chunks):")
    smallest_slug = filings_df.loc[filings_df["text"].str.len().idxmin(), "slug"]
    for _, row in chunks_df[chunks_df["slug"] == smallest_slug].head(2).iterrows():
        print(f"  [{row['slug']} chunk {row['chunk_index']}, {row['n_chars']} chars]")
        print(f"  {row['chunk_text']!r}")
        print()

    print(f"[chunking] Example chunks -- master circular (chunks 0, 1, and a chunk boundary check):")
    largest_slug = filings_df.loc[filings_df["text"].str.len().idxmax(), "slug"]
    master_chunks = chunks_df[chunks_df["slug"] == largest_slug].reset_index(drop=True)
    for i in [0, 1]:
        row = master_chunks.iloc[i]
        print(f"  [{row['slug']} chunk {row['chunk_index']}, {row['n_chars']} chars]")
        print(f"  {row['chunk_text'][:300]!r}...")
        print()
    # Check the overlap between two consecutive chunks in the middle of the document
    mid = len(master_chunks) // 2
    end_of_chunk = master_chunks.iloc[mid]["chunk_text"][-120:]
    start_of_next = master_chunks.iloc[mid + 1]["chunk_text"][:120]
    print(f"  Overlap check at chunk {mid}->{mid+1}:")
    print(f"    end of chunk {mid}:   {end_of_chunk!r}")
    print(f"    start of chunk {mid+1}: {start_of_next!r}")


if __name__ == "__main__":
    main()
