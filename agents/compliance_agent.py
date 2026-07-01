"""
Wraps the Phase 4 RAG chain (chains/langchain_pipelines.py) into a CrewAI
tool + Agent.

Query-phrasing requirement enforced concretely, not just documented:
_ensure_natural_question() checks the constructed query ends in "?" and
meets a minimum word count; a terse fragment gets wrapped into a natural-
question template before ever reaching retrieve(). This is exactly the
kind of place the Phase 4 lesson (keyword-style queries retrieve the wrong
chunks with this embedding model) could get silently violated, so it's
enforced in code here, not left to convention.

Decoding/hallucination risk: answer_question() already uses
ChatGoogleGenerativeAI(temperature=0) -- no nucleus sampling anywhere in
this path. The Phase 3 SBI/SEBS hallucination was specific to
distilbart-cnn-12-6 with top_p=0.9 sampling in the standalone decoding
comparison; this agent never touches that model or that decoding mode.

Honest corpus-scope framing: the 10 circulars in the RAG corpus are
general market-wide SEBI regulations (MPS, LODR, mutual funds,
surveillance, etc.), not company-specific filings. The company name is
used to label this tool's output, but deliberately NOT embedded into the
question sent to the RAG chain -- see the query-narrowness finding below.

Query-narrowness finding (discovered live, not assumed): a broader
question ("what obligations OR relaxations apply...") got DECLINED by the
strict grounding prompt even when it retrieved the exact correct chunk
with a BETTER similarity score than a working query -- because a
narrowly-scoped circular (e.g. a one-time relaxation notice) genuinely
can't fully answer a broader compound question, and the strict "answer
ONLY from context" instruction correctly refuses to overreach. This isn't
a bug in the grounding chain; it means _ensure_natural_question()'s
template must ask ONE narrow, specific thing (mirroring the phrasing
pattern of a verified-working query: "what has SEBI granted/specified
regarding X") rather than a compound or open-ended question, or genuinely
answerable questions will get falsely declined.

Ticker -> company name resolution reuses data/ingest_news.py's
TICKER_QUERIES mapping rather than redefining it.

compliance_research is decorated with result_as_answer=True -- see
quant_agent.py's docstring for the general rationale. It matters even more
here: this tool already makes its own internal Gemini call (via
answer_question()), separate from and in addition to CrewAI's own
agent-loop calls -- the exact compounding effect that caused the first two
Phase 5 end-to-end crew attempts to hit the free-tier RPM limit (see
agents/rate_limiter.py). result_as_answer=True removes one of those calls
outright rather than just spacing it out.
"""

import sys
from pathlib import Path

from crewai import Agent, LLM
from crewai.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "chains"))
sys.path.insert(0, str(PROJECT_ROOT / "data"))
from langchain_pipelines import answer_question  # noqa: E402
from ingest_news import TICKER_QUERIES  # noqa: E402

MIN_QUESTION_WORDS = 5


def _ensure_natural_question(fragment: str) -> str:
    """Guards against a terse fragment reaching retrieve() -- see module
    docstring. Wraps into a narrow, single-focus natural-question template
    if the input doesn't already look like a proper question -- deliberately
    NOT a compound/open-ended template, per the query-narrowness finding
    documented above (a broader template got falsely declined even when
    retrieval was correct)."""
    looks_like_question = fragment.strip().endswith("?") and len(fragment.split()) >= MIN_QUESTION_WORDS
    if looks_like_question:
        return fragment
    return f"What has SEBI specified or granted regarding {fragment}?"


@tool("Compliance Research", result_as_answer=True)
def compliance_research(ticker: str, topic: str = "Minimum Public Shareholding compliance") -> str:
    """Answers regulatory/compliance questions grounded in the real
    10-circular SEBI corpus for an NSE ticker (e.g. 'RELIANCE.NS'). The
    corpus contains general market-wide SEBI regulations, not
    company-specific filings. `topic` should name ONE narrow, specific
    thing SEBI addressed (e.g. "Minimum Public Shareholding compliance",
    "FPI net settlement") -- broad/compound topics (e.g. "compliance
    obligations" generally) tend to get correctly declined by the strict
    grounding check even when retrieval succeeds, per a confirmed Phase 5
    finding (see module docstring). Every answer is either grounded with
    [Source: <slug>] citations or explicitly states it lacks sufficient
    grounding -- never an ungrounded claim.
    """
    company_name = TICKER_QUERIES.get(ticker, ticker)
    query = _ensure_natural_question(topic)

    result = answer_question(query)

    lines = [f"=== Compliance Research: {ticker} ({company_name}) -- topic: {topic} ===\n"]
    lines.append(f"Query sent to RAG chain: {query!r}\n")
    lines.append(f"Answer:\n{result['answer']}\n")
    lines.append(f"Grounded (citation present): {result['has_citation']}")
    lines.append(f"Declined (insufficient grounding): {result['declined']}")
    lines.append("\nRetrieved chunks (for traceability):")
    for c in result["chunks"][:3]:
        lines.append(f"  score={c['score']:.4f}  slug={c['slug']}  chunk={c['chunk_index']}")

    return "\n".join(lines)


def create_compliance_agent(llm: LLM) -> Agent:
    return Agent(
        role="Compliance Researcher",
        goal=(
            "Answer regulatory/compliance questions for the requested "
            "ticker using the compliance_research tool, always reporting "
            "whether the answer is grounded with citations or explicitly "
            "declined for insufficient grounding -- never present an "
            "ungrounded claim as if it were sourced."
        ),
        backstory=(
            "You are a compliance researcher who only reports what the "
            "SEBI circular corpus actually supports. You always call the "
            "compliance_research tool and report its output faithfully, "
            "including citations or the explicit grounding-failure "
            "statement -- you never fill gaps with your own general "
            "knowledge of securities law."
        ),
        tools=[compliance_research],
        llm=llm,
        verbose=True,
    )


if __name__ == "__main__":
    # Single call here deliberately (quota-conscious, see module docstring's
    # rate-limit history) -- the negative/out-of-corpus decline behavior was
    # already thoroughly verified against answer_question() directly in
    # Phase 4; this call is specifically to confirm the narrowed query
    # template (the fix for the query-narrowness finding above) actually
    # grounds correctly through this agent's wrapper.
    print(compliance_research.run(ticker="RELIANCE.NS", topic="Minimum Public Shareholding compliance"))
