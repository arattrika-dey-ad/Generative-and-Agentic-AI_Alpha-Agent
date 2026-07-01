"""
Regex-based text cleaning, tokenization, lowercasing, and stopword removal
for AlphaAgent's news/filings text.

Cleaning steps, in order:
    1. Lowercase
    2. Strip URLs
    3. Strip everything except letters, digits, and whitespace -- digits are
       kept deliberately (financial text like "Q3" or "49%" carries signal
       that a generic text-cleaning pipeline would otherwise discard)
    4. Collapse repeated whitespace
    5. Tokenize on \\w+
    6. Remove stopwords using spaCy's STOP_WORDS set (reused rather than
       adding nltk as a second, overlapping NLP dependency, since spaCy is
       already required for nlp/ner_extraction.py)
    7. Drop single-character tokens (near-universally noise for TF-IDF/NER,
       e.g. "d" from "D-Street" -- unlike the IT/stopword collision, this
       isn't a judgment call, so no evidence-gathering step first)

clean_text()/tokenize() are generic to any raw text string, so the same
functions apply to filing text once data/ingest_filings.py exists -- this
script's main() currently only runs the news headline corpus, since that's
the only text source ingested so far.
"""

import re
from pathlib import Path

import pandas as pd
from spacy.lang.en.stop_words import STOP_WORDS

RAW_NEWS_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "news" / "gdelt_headlines.csv"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "news"
OUT_PATH = PROCESSED_DIR / "cleaned_headlines.csv"

URL_RE = re.compile(r"http\S+|www\.\S+")
NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"\w+")


def clean_text(text: str) -> str:
    """Lowercase, strip URLs, strip non-alphanumeric characters (digits kept), collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = URL_RE.sub(" ", text)
    text = NON_ALNUM_RE.sub(" ", text)
    text = WHITESPACE_RE.sub(" ", text).strip()
    return text


def tokenize(cleaned_text: str) -> list[str]:
    """Tokenize already-cleaned text, remove stopwords and single-character tokens."""
    tokens = TOKEN_RE.findall(cleaned_text)
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def main() -> None:
    if not RAW_NEWS_PATH.exists():
        raise FileNotFoundError(f"{RAW_NEWS_PATH} not found -- run data/ingest_news.py first.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_NEWS_PATH)
    df["cleaned_text"] = df["title"].apply(clean_text)
    df["tokens"] = df["cleaned_text"].apply(tokenize)
    df["token_count"] = df["tokens"].apply(len)

    empty_mask = df["token_count"] == 0
    n_empty = int(empty_mask.sum())
    if n_empty:
        print(f"[preprocess] Dropping {n_empty} rows that cleaned to zero tokens "
              f"(not fabricating content for them)")
    df = df[~empty_mask].reset_index(drop=True)

    out_df = df[["ticker", "domain", "seendate", "title", "cleaned_text", "tokens", "token_count"]].copy()
    out_df["tokens"] = out_df["tokens"].apply(lambda toks: " ".join(toks))
    out_df.to_csv(OUT_PATH, index=False)
    print(f"[preprocess] Saved {len(out_df)} cleaned rows -> {OUT_PATH}")

    print(f"\n[preprocess] Before/after examples:")
    sample = df.sample(n=8, random_state=3)
    for _, row in sample.iterrows():
        print(f"  RAW:     {row['title']}")
        print(f"  CLEANED: {row['cleaned_text']}")
        print(f"  TOKENS:  {row['tokens']}")
        print()


if __name__ == "__main__":
    main()
