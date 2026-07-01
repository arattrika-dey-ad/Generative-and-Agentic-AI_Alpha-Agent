"""
Retrieval function over the persisted SEBI circulars vector store
(rag/vector_store.py) -- returns top-k relevant chunks with full source
metadata, for use by chains/langchain_pipelines.py and, later, the
Compliance Agent.

*** QUERY PHRASING REQUIREMENT -- READ BEFORE CALLING retrieve() ***
Phrase queries as natural questions/sentences, NOT bare keyword phrases.
Verified directly during rag/vector_store.py's build: a terse query
("Minimum Public Shareholding relaxation") retrieved the WRONG circular
entirely, while a natural-question phrasing of the identical intent
("What relaxation has SEBI granted for Minimum Public Shareholding (MPS)
compliance?") correctly surfaced the right chunks as the top results.
all-MiniLM-L6-v2 (the embedding model backing this store) is trained on
sentence/question-length text, not keyword phrases -- this is a real,
confirmed characteristic of the embedding model, not a bug, and it applies
to every query issued here, including from chains/langchain_pipelines.py
and any future agent code.

Known limitation, not fixed (revisit with evidence, not preemptively):
chunks dominated by page-header boilerplate (page numbers, circular
reference IDs) embed measurably worse than the same substantive content
without it -- 0.48 vs. 0.36 cosine similarity in a direct comparison
(~25% relative drop), confirmed during rag/vector_store.py's debugging.
Query phrasing was the dominant fix for the sanity check and no
boilerplate-heavy chunk has yet been observed displacing a genuinely
relevant one in practice. If that changes once this retriever is exercised
with more real queries (especially in Phase 5), that's the trigger to
strip boilerplate before chunking, not before.
"""

from pathlib import Path

from vector_store import build_vector_store

QUERY_PHRASING_REMINDER = (
    "Phrase queries as natural questions, not keyword phrases -- "
    "see module docstring."
)

DEFAULT_TOP_K = 5

_store = None  # lazily built/loaded on first retrieve() call


def _get_store():
    global _store
    if _store is None:
        _store = build_vector_store()
    return _store


def retrieve(query: str, top_k: int = DEFAULT_TOP_K) -> list[dict]:
    """Retrieves the top_k most relevant chunks for `query`.

    `query` MUST be phrased as a natural question/sentence -- see
    QUERY_PHRASING_REMINDER and the module docstring.

    Returns a list of dicts, each with:
        chunk_text, slug, detail_url, chunk_index, score
    (score is Chroma's raw distance -- LOWER means more similar.)
    """
    store = _get_store()
    results = store.similarity_search_with_score(query, k=top_k)
    return [
        {
            "chunk_text": doc.page_content,
            "slug": doc.metadata["slug"],
            "detail_url": doc.metadata["detail_url"],
            "chunk_index": doc.metadata["chunk_index"],
            "score": score,
        }
        for doc, score in results
    ]


if __name__ == "__main__":
    test_query = "What relaxation has SEBI granted for Minimum Public Shareholding (MPS) compliance?"
    print(f"[retriever] {QUERY_PHRASING_REMINDER}")
    print(f"[retriever] Test query: {test_query!r}\n")

    results = retrieve(test_query)
    for i, r in enumerate(results, start=1):
        print(f"{i}. score={r['score']:.4f}  slug={r['slug']}  chunk={r['chunk_index']}")
        print(f"   url: {r['detail_url']}")
        print(f"   text: {r['chunk_text'][:200]!r}")
        print()
