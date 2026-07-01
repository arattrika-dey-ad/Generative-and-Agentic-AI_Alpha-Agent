"""
TF-IDF baseline embeddings over AlphaAgent's cleaned news headline corpus --
set aside for later comparison against fine-tuned transformer embeddings
in Phase 3.

Input is preprocess.py's `tokens` column (already lowercased, regex-cleaned,
stopword-filtered, single-character-filtered), not the raw headline text --
this reuses that cleaning pass directly instead of re-deriving it, and
avoids double-applying stopword removal (TF-IDF's own stop_words list is
deliberately left unset since the input is already clean).

Saves:
    data/processed/news/tfidf_vectorizer.joblib -- fitted vectorizer
        (vocabulary + IDF weights)
    data/processed/news/tfidf_matrix.npz         -- transformed sparse matrix
"""

from pathlib import Path

import joblib
import pandas as pd
import scipy.sparse
from sklearn.feature_extraction.text import TfidfVectorizer

CLEANED_NEWS_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "news" / "cleaned_headlines.csv"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "news"
VECTORIZER_PATH = PROCESSED_DIR / "tfidf_vectorizer.joblib"
MATRIX_PATH = PROCESSED_DIR / "tfidf_matrix.npz"

NGRAM_RANGE = (1, 2)
MAX_FEATURES = 3000
MIN_DF = 2


def main() -> None:
    if not CLEANED_NEWS_PATH.exists():
        raise FileNotFoundError(f"{CLEANED_NEWS_PATH} not found -- run nlp/preprocess.py first.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(CLEANED_NEWS_PATH)
    corpus = df["tokens"].fillna("").astype(str)

    vectorizer = TfidfVectorizer(ngram_range=NGRAM_RANGE, max_features=MAX_FEATURES, min_df=MIN_DF)
    matrix = vectorizer.fit_transform(corpus)

    joblib.dump(vectorizer, VECTORIZER_PATH)
    scipy.sparse.save_npz(MATRIX_PATH, matrix)

    print(f"[embeddings_baseline] Corpus: {matrix.shape[0]} headlines, "
          f"vocabulary: {matrix.shape[1]} terms (max_features={MAX_FEATURES}, min_df={MIN_DF})")
    print(f"[embeddings_baseline] Saved vectorizer -> {VECTORIZER_PATH}")
    print(f"[embeddings_baseline] Saved TF-IDF matrix -> {MATRIX_PATH}")

    feature_names = vectorizer.get_feature_names_out()
    print(f"\n[embeddings_baseline] Top TF-IDF terms for sample headlines:")
    sample_idx = df.sample(n=6, random_state=5).index
    for i in sample_idx:
        row = matrix.getrow(i).toarray().ravel()
        top_idx = row.argsort()[::-1][:5]
        top_terms = [(feature_names[j], round(float(row[j]), 3)) for j in top_idx if row[j] > 0]
        print(f"  {df.loc[i, 'title']}")
        print(f"    -> {top_terms}")


if __name__ == "__main__":
    main()
