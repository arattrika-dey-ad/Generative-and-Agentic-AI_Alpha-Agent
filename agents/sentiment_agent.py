"""
Wraps the Phase 3 fine-tuned DistilBERT sentiment model into a CrewAI
tool + Agent.

Loads the actual saved checkpoint from models/checkpoints/sentiment_finetune/
via from_pretrained() -- NOT the base distilbert-base-uncased model. Asserts
model.config.num_labels == 3 as a concrete, checkable guard against silently
falling back to a base 2-label model, rather than trusting the load path
implicitly.

Aggregates sentiment across the ticker's real Phase 2 GDELT headlines
(data/processed/news/cleaned_headlines.csv), using the RAW `title` column --
consistent with how the model was actually validated in Phase 3's
qualitative comparison, not the regex-cleaned tokens.

Tickers with thin headline coverage (e.g. PIIND.NS: 16 headlines vs. up to
250 for large-caps, a real Phase 2 finding) get an explicit low-confidence
warning rather than presenting a percentage as if backed by a robust
sample size.

Applies the Phase 2 NER relevance-filter finding (validated on the Tata
Sons/Tata Power case, documented as "a reusable relevance-filter signal
for later phases") -- only headlines where the ticker's company name is
confirmed present among nlp/ner_extraction.py's extracted ORG entities are
scored. Company names appear as multiple real surface forms per ticker
("Reliance" / "RIL" / "Reliance Industries" all refer to RELIANCE.NS, per
the actual entity counts in data/processed/news/ner_entities.csv), so
TICKER_ALIASES below is a short per-ticker alias list grounded in that
real data, matched case-insensitively as a substring -- not exact string
equality, which would badly under-match. Roughly 31% of headlines (541 of
1721) have zero extracted entities at all; these are excluded from the
relevance-confirmed set (their relevance can't be confirmed) rather than
silently included, and the exclusion count is reported in the output so
the filter's impact is visible, not hidden.

sentiment_analysis is decorated with result_as_answer=True -- see
quant_agent.py's docstring for the two reasons (quota reduction + a
structural verbatim guarantee, not just a prompt request) that apply
identically here.
"""

from pathlib import Path

import pandas as pd
import torch
from crewai import Agent, LLM
from crewai.tools import tool
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "sentiment_finetune"
CLEANED_NEWS_PATH = PROJECT_ROOT / "data" / "processed" / "news" / "cleaned_headlines.csv"
NER_ENTITIES_PATH = PROJECT_ROOT / "data" / "processed" / "news" / "ner_entities.csv"

ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
THIN_COVERAGE_THRESHOLD = 50  # below this headline count, flag low confidence
MAX_LENGTH = 96

# Grounded in real entity_text counts observed in ner_entities.csv per
# ticker (see module docstring) -- not guessed. Deliberately excludes
# over-broad aliases that would cause false matches (e.g. bare "Tata" for
# TATAPOWER.NS, which is ambiguous with other Tata group companies; "HDB"
# for HDFCBANK.NS, which is the distinct HDB Financial subsidiary).
TICKER_ALIASES = {
    "RELIANCE.NS": ["reliance", "ril"],
    "TCS.NS": ["tcs", "tata consultancy"],
    "INFY.NS": ["infosys"],
    "HDFCBANK.NS": ["hdfc bank"],
    "SUNPHARMA.NS": ["sun pharma"],
    "MARUTI.NS": ["maruti"],
    "TATAPOWER.NS": ["tata power"],
    "PIIND.NS": ["pi industries", "pi ind"],
}


def _relevance_confirmed_titles(ticker: str) -> set[str]:
    """Titles where `ticker`'s company name is confirmed present among that
    headline's extracted ORG entities -- the Phase 2 NER relevance filter."""
    if not NER_ENTITIES_PATH.exists():
        raise FileNotFoundError(f"{NER_ENTITIES_PATH} not found -- run nlp/ner_extraction.py first.")

    aliases = TICKER_ALIASES.get(ticker, [])
    if not aliases:
        return set()

    # keep_default_na=False: spaCy genuinely extracts the literal string
    # "NA" as an ORG entity from some headlines (e.g. a truncated "NASDAQ"
    # or a stray "1.2 NA" token) -- confirmed real rows in
    # ner_entities.csv (SUNPHARMA.NS, MARUTI.NS). Pandas' default NA-value
    # inference silently coerces that literal "NA" string into a float
    # NaN on read, which then crashes the `alias in text` check below with
    # "argument of type 'float' is not iterable". This column has no
    # legitimate missing values -- every row is a real extracted entity --
    # so disabling NA inference is correct, not a workaround.
    ner = pd.read_csv(NER_ENTITIES_PATH, keep_default_na=False)
    ner = ner[ner["ticker"] == ticker]
    entity_lower = ner["entity_text"].str.lower()
    mask = entity_lower.apply(lambda text: any(alias in text for alias in aliases))
    return set(ner.loc[mask, "title"])

_model = None
_tokenizer = None


def _load_model():
    global _model, _tokenizer
    if _model is None:
        if not CHECKPOINT_DIR.exists():
            raise FileNotFoundError(
                f"{CHECKPOINT_DIR} not found -- run models/sentiment_finetune.py first."
            )
        _tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(CHECKPOINT_DIR)
        assert _model.config.num_labels == 3, (
            f"Expected the 3-class Phase 3 fine-tuned checkpoint, got "
            f"num_labels={_model.config.num_labels} -- this looks like a base "
            f"model, not the fine-tuned checkpoint. Refusing to proceed."
        )
        _model.eval()
    return _model, _tokenizer


def _predict_batch(texts: list[str]) -> list[str]:
    model, tokenizer = _load_model()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            enc = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")
            logits = model(**enc).logits
            batch_preds = logits.argmax(dim=-1).tolist()
            preds.extend(ID2LABEL[p] for p in batch_preds)
    return preds


@tool("Sentiment Analysis", result_as_answer=True)
def sentiment_analysis(ticker: str) -> str:
    """Aggregates fine-tuned DistilBERT sentiment across a ticker's real
    Phase 2 GDELT news headlines (e.g. 'RELIANCE.NS'), restricted to
    headlines where the ticker's company name is confirmed present among
    spaCy-extracted ORG entities (the Phase 2 NER relevance filter).
    Returns the aggregate sentiment distribution, a few example headlines
    with their individual predictions, how many headlines were excluded
    for lacking a confirmed relevance match, and a low-confidence warning
    if fewer than 50 relevance-confirmed headlines remain.
    """
    if not CLEANED_NEWS_PATH.exists():
        raise FileNotFoundError(f"{CLEANED_NEWS_PATH} not found -- run nlp/preprocess.py first.")

    df = pd.read_csv(CLEANED_NEWS_PATH)
    raw_ticker_df = df[df["ticker"] == ticker]

    if raw_ticker_df.empty:
        return f"No real headlines found for {ticker} in the Phase 2 news corpus."

    relevant_titles = _relevance_confirmed_titles(ticker)
    ticker_df = raw_ticker_df[raw_ticker_df["title"].isin(relevant_titles)].copy()
    n_excluded = len(raw_ticker_df) - len(ticker_df)

    if ticker_df.empty:
        return (
            f"=== Sentiment Analysis: {ticker} ===\n\n"
            f"{len(raw_ticker_df)} raw headlines found, but 0 had a confirmed "
            f"company-name match among extracted entities -- no relevance-confirmed "
            f"headlines to score."
        )

    titles = ticker_df["title"].tolist()
    preds = _predict_batch(titles)
    ticker_df["sentiment"] = preds

    n = len(ticker_df)
    dist = ticker_df["sentiment"].value_counts(normalize=True)

    lines = [f"=== Sentiment Analysis: {ticker} ===\n"]
    if n < THIN_COVERAGE_THRESHOLD:
        lines.append(
            f"*** LOW-CONFIDENCE WARNING: only {n} relevance-confirmed headlines "
            f"available for {ticker} (vs. up to 250 for large-caps in this basket, "
            f"per Phase 2) -- treat this distribution as a rough signal, not a "
            f"robust estimate. ***\n"
        )
    lines.append(
        f"Headlines analyzed: {n} (relevance-confirmed via Phase 2 NER filter; "
        f"{n_excluded} of {len(raw_ticker_df)} raw headlines excluded for lacking "
        f"a confirmed company-name match)"
    )
    for label in ["positive", "neutral", "negative"]:
        pct = dist.get(label, 0.0)
        lines.append(f"  {label}: {pct:.1%}")

    lines.append("\nExample headlines with predictions:")
    for _, row in ticker_df.sample(n=min(5, n), random_state=42).iterrows():
        lines.append(f"  [{row['sentiment']}] {row['title']}")

    return "\n".join(lines)


def create_sentiment_agent(llm: LLM) -> Agent:
    return Agent(
        role="Sentiment Analyst",
        goal=(
            "Report aggregate news sentiment for the requested ticker using "
            "the sentiment_analysis tool, always including the headline count "
            "and any low-confidence warning for thin coverage -- never present "
            "a sentiment percentage without stating how many real headlines it's "
            "based on."
        ),
        backstory=(
            "You are a sentiment analyst who reports real, headline-grounded "
            "sentiment distributions, not vibes. You always call the "
            "sentiment_analysis tool and report its output faithfully, "
            "including sample size and any low-confidence warnings."
        ),
        tools=[sentiment_analysis],
        llm=llm,
        verbose=True,
    )


if __name__ == "__main__":
    print(sentiment_analysis.run(ticker="RELIANCE.NS"))
    print()
    print(sentiment_analysis.run(ticker="PIIND.NS"))
