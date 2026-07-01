"""
LangChain RAG chain over the SEBI circulars vector store: retrieve ->
prompt (with citations injected) -> Gemini Flash -> parsed, cited answer.

Enforces "no ungrounded claims" via the system prompt: the model is
instructed to answer ONLY from the retrieved context, cite [Source: <slug>]
for every claim, and output an exact, checkable sentence when the
retrieved context doesn't actually contain enough to answer the question --
rather than trust free-form hedging. A lightweight post-check verifies the
answer actually contains a citation marker or the exact decline phrase.

Queries sent to retrieve() must be phrased as natural questions -- see
rag/retriever.py's module docstring for why (confirmed during Phase 4:
keyword-style queries retrieve the wrong chunks with this embedding model).

Uses ChatGoogleGenerativeAI, which reads GOOGLE_API_KEY from .env by
default (confirmed directly from the installed library's source during
Phase 4 planning) -- no key renaming or explicit passing needed.

Rate limiting: this chain's own Gemini call consults the shared
agents/rate_limiter.py before firing, the same choke point CrewAI's
RateLimitedLLM (agents/crew.py) uses. This is a Phase 5 addition -- Phase
4's standalone chain never needed it on its own quota budget, but once
CrewAI orchestration calls this chain from inside a tool
(agents/compliance_agent.py), its call has to be visible to the same
process-wide limiter as every other Gemini call, since both draw against
the identical free-tier quota. A minor layering inversion (Phase 4 code
importing from agents/, a Phase 5 directory) accepted deliberately rather
than introducing a new top-level shared-utils folder the brief didn't ask
for.
"""

import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "rag"))
sys.path.insert(0, str(PROJECT_ROOT / "agents"))
from retriever import DEFAULT_TOP_K, retrieve  # noqa: E402
from rate_limiter import wait_for_rate_limit  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

# Pinned to gemini-2.5-flash specifically (not the "gemini-flash-latest"
# alias, which server-resolves to gemini-3.5-flash) -- chosen for quota
# stability (separate 20 req/day free-tier quota per model; 3.5 Flash's
# quota was exhausted during Phase 5 testing) and because it's the exact
# model already verified working end-to-end in Phase 4, not a capability
# downgrade. This is the project default going forward; do not switch back
# to gemini-flash-latest just because a different model's quota resets
# sooner -- see agents/crew.py for the documented fallback order if this
# model's own quota is ever exhausted.
MODEL_NAME = "gemini-2.5-flash"

DECLINE_PHRASE = "I don't have sufficient grounding in the retrieved SEBI circulars to answer this question."

SYSTEM_PROMPT = f"""You are a compliance research assistant answering questions about SEBI \
regulatory circulars. Answer ONLY using the information in the provided context chunks below \
-- never use your own general knowledge, even if you know the answer. For every factual claim \
in your answer, cite its source using the exact format [Source: <slug>]. If the context does \
not contain enough relevant information to answer the question, respond with EXACTLY this \
sentence and nothing else: "{DECLINE_PHRASE}\""""

_prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])
_llm = ChatGoogleGenerativeAI(model=MODEL_NAME, temperature=0)
_chain = _prompt | _llm


def format_context(chunks: list[dict]) -> str:
    parts = [f"[Source: {c['slug']}, chunk {c['chunk_index']}]\n{c['chunk_text']}" for c in chunks]
    return "\n\n---\n\n".join(parts)


def extract_text(response) -> str:
    """Handles both a plain string and the list-of-content-blocks
    response.content format confirmed during Phase 4 planning verification
    -- defensive rather than assuming one shape."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return str(content)


def answer_question(query: str, top_k: int = DEFAULT_TOP_K) -> dict:
    chunks = retrieve(query, top_k=top_k)
    context = format_context(chunks)

    wait_for_rate_limit()
    response = _chain.invoke({"context": context, "question": query})
    answer = extract_text(response)

    has_citation = bool(re.search(r"\[Source:\s*[\w-]+", answer))
    declined = DECLINE_PHRASE in answer

    return {
        "query": query,
        "answer": answer,
        "chunks": chunks,
        "has_citation": has_citation,
        "declined": declined,
    }


def print_result(result: dict) -> None:
    print(f"Query: {result['query']}\n")
    print("Retrieved chunks:")
    for c in result["chunks"]:
        print(f"  score={c['score']:.4f}  slug={c['slug']}  chunk={c['chunk_index']}")
        print(f"    {c['chunk_text'][:150]!r}")
    print(f"\nAnswer:\n{result['answer']}\n")
    print(f"Contains citation marker: {result['has_citation']}")
    print(f"Declined (exact decline phrase used): {result['declined']}")


if __name__ == "__main__":
    positive_query = "What relaxation has SEBI granted for Minimum Public Shareholding (MPS) compliance?"
    negative_query = "What does SEBI's circular say about cryptocurrency and digital asset trading regulations?"

    print("=" * 80)
    print("POSITIVE QUERY (should ground well)")
    print("=" * 80)
    print_result(answer_question(positive_query))

    print()
    print("=" * 80)
    print("NEGATIVE QUERY (genuinely out-of-corpus -- none of the 10 circulars cover this)")
    print("=" * 80)
    print_result(answer_question(negative_query))
