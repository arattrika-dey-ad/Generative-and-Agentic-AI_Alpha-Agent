"""
spaCy NER over AlphaAgent's news headlines -- extracts company names,
regulatory bodies, and dates.

Runs on RAW headline text (title), not preprocess.py's cleaned/tokenized
output: spaCy's statistical NER relies partly on capitalization and
punctuation as entity-boundary signals, so lowercased/punctuation-stripped
text would degrade extraction quality. Cleaning and NER are separate,
parallel consumers of the same raw text, not a pipeline where one feeds
the other.

Entity categories:
    - ORG, DATE: spaCy's native labels cover "company names" and "dates"
      directly.
    - "regulatory bodies" has no native spaCy label, so ORG entities are
      further split by a small known-regulator name match: SEBI, RBI, NSE,
      BSE, IRDAI, MCA -> sub_category="regulatory_body"; every other ORG
      -> sub_category="company_or_org".

Model: en_core_web_sm -- small English pipeline, sufficient accuracy for
ORG/DATE on short financial headlines without the download/compute cost of
md/lg/trf, appropriate for this project's scale.
"""

from pathlib import Path

import pandas as pd
import spacy

CLEANED_NEWS_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "news" / "cleaned_headlines.csv"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "news"
OUT_PATH = PROCESSED_DIR / "ner_entities.csv"

REGULATORY_BODIES = {"sebi", "rbi", "nse", "bse", "irdai", "mca"}

TATA_SANITY_CHECK_TITLE = "RBI NBFC rule poses a hurdle for Tata Son plans to remain unlisted"


def load_model() -> "spacy.language.Language":
    return spacy.load("en_core_web_sm")


def extract_entities(nlp: "spacy.language.Language", text: str) -> list[dict]:
    doc = nlp(text)
    results = []
    for ent in doc.ents:
        if ent.label_ not in ("ORG", "DATE"):
            continue
        sub_category = None
        if ent.label_ == "ORG":
            sub_category = "regulatory_body" if ent.text.lower() in REGULATORY_BODIES else "company_or_org"
        results.append({"entity_text": ent.text, "entity_label": ent.label_, "sub_category": sub_category})
    return results


def main() -> None:
    if not CLEANED_NEWS_PATH.exists():
        raise FileNotFoundError(f"{CLEANED_NEWS_PATH} not found -- run nlp/preprocess.py first.")

    nlp = load_model()

    print("[ner_extraction] Sanity check -- Tata Sons / Tata Power headline:")
    print(f"  Title: {TATA_SANITY_CHECK_TITLE!r}")
    for ent in extract_entities(nlp, TATA_SANITY_CHECK_TITLE):
        print(f"    {ent['entity_label']:6s} sub={str(ent['sub_category']):16s} text={ent['entity_text']!r}")
    print()

    df = pd.read_csv(CLEANED_NEWS_PATH)

    rows = []
    for _, row in df.iterrows():
        for ent in extract_entities(nlp, row["title"]):
            rows.append({
                "ticker": row["ticker"],
                "title": row["title"],
                "entity_text": ent["entity_text"],
                "entity_label": ent["entity_label"],
                "sub_category": ent["sub_category"],
            })

    out_df = pd.DataFrame(rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"[ner_extraction] Extracted {len(out_df)} entities from {len(df)} headlines -> {OUT_PATH}")

    print(f"\n[ner_extraction] Real examples:")
    sample_titles = df["title"].drop_duplicates().sample(n=8, random_state=11)
    for title in sample_titles:
        ents = extract_entities(nlp, title)
        print(f"  {title}")
        if ents:
            for e in ents:
                print(f"    -> {e['entity_label']:6s} sub={str(e['sub_category']):16s} {e['entity_text']!r}")
        else:
            print(f"    -> (no ORG/DATE entities found)")
        print()


if __name__ == "__main__":
    main()
