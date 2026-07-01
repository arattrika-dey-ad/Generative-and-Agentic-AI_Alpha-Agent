"""
Embeds the chunked SEBI circulars (rag/chunking.py output) with
sentence-transformers/all-MiniLM-L6-v2 and persists them to a local Chroma
vector store, so retrieval doesn't require rebuilding from scratch every run.

Uses a small custom Embeddings wrapper around SentenceTransformer rather
than the separate langchain-huggingface package -- LangChain's Embeddings
interface only requires two methods (embed_documents, embed_query), which
sentence-transformers' .encode() already covers directly, so a new
dependency isn't needed just for this.

Persisted to data/processed/rag/chroma_db/ (gitignored, regenerable).

Query phrasing matters for this embedding model: a terse keyword-style
query ("Minimum Public Shareholding relaxation") retrieved the WRONG
circular in initial testing -- a natural-question phrasing of the exact
same query ("What relaxation has SEBI granted for Minimum Public
Shareholding (MPS) compliance?") correctly surfaced the right chunks as
the top results instead. Verified directly with raw cosine similarity,
bypassing Chroma, that this is a real embedding-model characteristic
(all-MiniLM-L6-v2 is trained on sentence/question-length text, not bare
keyword phrases), not a bug in the store or its distance metric. Queries
in rag/retriever.py and downstream should be phrased as natural questions.

Secondary, smaller factor observed during the same debugging: chunks
dominated by page-header boilerplate (page numbers, circular reference
IDs) embed measurably worse than the same content without it (0.36 vs
0.48 cosine similarity in one direct comparison) -- consistent with the
chunking.py review note to watch for this. Not stripped yet since the
query-phrasing fix alone resolved the practical retrieval failure; revisit
if boilerplate-heavy chunks keep displacing genuinely relevant ones once
rag/retriever.py is exercised with more real queries.
"""

from pathlib import Path

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "rag" / "chunks.csv"
PERSIST_DIR = PROJECT_ROOT / "data" / "processed" / "rag" / "chroma_db"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "sebi_circulars"


class SentenceTransformerEmbeddings(Embeddings):
    """Minimal LangChain Embeddings wrapper around sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(list(texts), show_progress_bar=False).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode([text], show_progress_bar=False)[0].tolist()


def build_vector_store(rebuild: bool = False) -> Chroma:
    embeddings = SentenceTransformerEmbeddings()

    if PERSIST_DIR.exists() and not rebuild:
        print(f"[vector_store] Loading existing store from {PERSIST_DIR}")
        return Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(PERSIST_DIR),
        )

    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"{CHUNKS_PATH} not found -- run rag/chunking.py first.")

    chunks_df = pd.read_csv(CHUNKS_PATH)
    print(f"[vector_store] Building store from {len(chunks_df)} chunks...")

    texts = chunks_df["chunk_text"].tolist()
    metadatas = chunks_df[["slug", "detail_url", "pdf_url", "chunk_index", "n_chars"]].to_dict("records")
    ids = [f"{row['slug']}-{row['chunk_index']}" for _, row in chunks_df.iterrows()]

    PERSIST_DIR.parent.mkdir(parents=True, exist_ok=True)
    store = Chroma.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
        ids=ids,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    print(f"[vector_store] Persisted {len(texts)} chunks -> {PERSIST_DIR}")
    return store


def main() -> None:
    store = build_vector_store()

    count = store._collection.count()
    print(f"\n[vector_store] Store contains {count} chunks")

    chunks_df = pd.read_csv(CHUNKS_PATH)
    assert count == len(chunks_df), f"Chunk count mismatch: store has {count}, chunks.csv has {len(chunks_df)}"
    print(f"[vector_store] Confirmed: store count matches chunks.csv ({len(chunks_df)})")

    sanity_query = "What relaxation has SEBI granted for Minimum Public Shareholding (MPS) compliance?"
    print(f"\n[vector_store] Sanity query (phrased as a natural question -- see module docstring "
          f"for why that matters): {sanity_query!r}")
    results = store.similarity_search_with_score(sanity_query, k=3)
    for doc, score in results:
        print(f"  score={score:.4f}  slug={doc.metadata['slug']}  chunk={doc.metadata['chunk_index']}")
        print(f"    {doc.page_content[:200]!r}")
        print()


if __name__ == "__main__":
    main()
