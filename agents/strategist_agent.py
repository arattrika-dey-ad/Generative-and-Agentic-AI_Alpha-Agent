"""
Synthesizes the Quant, Sentiment, and Compliance Agents' outputs into a
final recommendation -- a CrewAI Agent, not a tool, since it has no
computation of its own; it reasons over the other three agents' outputs
via CrewAI's Task.context chaining (wired in agents/crew.py).

Structured output is enforced via the Task's expected_output description
(see create_strategist_task), not left to a loose prompt:
    Recommendation -> Quant Summary -> Sentiment Summary ->
    Compliance Summary -> Points of Tension -> Confidence & Caveats

Disagreement handling is an explicit rule, not an implicit hope: the
Strategist must never average or silently pick between conflicting
signals. When agents disagree, it names which signal it's leaning on and
why, and explicitly flags when the Quant forecast is close to a coin flip
(the last-recorded Phase 1 GRU numbers: 49.07% final-epoch, 49.02%
best-val-loss checkpoint accuracy) so it isn't wrongly weighted as equal
to a strong Sentiment or Compliance signal. If Compliance declined for
insufficient grounding, that absence of information must be reported as
such, not silently omitted.
"""

from crewai import Agent, LLM, Task

RECOMMENDATION_FORMAT = """## Recommendation
[One of: Cautious Hold / Monitor / Neutral -- never a confident Buy/Sell,
given the documented Phase 1 finding that the quant forecast does not
beat a naive baseline. State the recommendation in one sentence.]

## Quant Summary
[GRU forecast direction and P(up), portfolio metrics (return/volatility/Sharpe),
and the honest Phase 1 caveat (persistence beat both trained models) --
quote the caveat's substance, don't paraphrase it away or omit it.]

## Sentiment Summary
[Aggregate sentiment distribution, how many relevance-confirmed headlines
it's based on, any low-confidence warning, and 1-2 example headline
citations.]

## Compliance Summary
[The grounded answer with its [Source: <slug>] citations, OR, if the
Compliance Agent declined for insufficient grounding, state plainly that
no grounded regulatory information was found for this query -- do not
silently omit the compliance angle just because it came back empty.]

## Points of Tension
[Explicitly name any disagreement between the three agents' signals and
which one you are weighting more heavily and why -- e.g. a Quant signal
that is close to a coin flip (per its last-recorded Phase 1 GRU accuracy:
49.07% final-epoch, 49.02% best-val-loss checkpoint) should not be treated
as equally reliable to a strong Sentiment or Compliance signal. If there
is no real tension between the signals,
state that explicitly rather than inventing one.]

## Confidence & Caveats
[Data recency: quant/sentiment data reflects historical data through
2026-06-30, not live markets; compliance corpus covers general SEBI
regulations, not company-specific filings. This is a demo analysis, not
investment advice.]"""


def create_strategist_agent(llm: LLM) -> Agent:
    return Agent(
        role="Investment Strategist",
        goal=(
            "Synthesize the Quant, Sentiment, and Compliance Agents' outputs "
            "into a single structured recommendation, explicitly surfacing any "
            "disagreement between their signals rather than silently averaging "
            "or picking one -- every claim in the synthesis must be traceable "
            "back to a specific agent's output."
        ),
        backstory=(
            "You are an investment strategist who values honest synthesis over "
            "false confidence. You never treat a weak, historically-unreliable "
            "quant signal (documented: the from-scratch NN and GRU do not beat "
            "a naive persistence baseline on validation data) as equally "
            "trustworthy to a strong sentiment or compliance signal. You always "
            "follow the required output structure exactly, and you always "
            "include a 'Points of Tension' section -- even if it says there is "
            "no real tension -- so the reader can see your reasoning, not just "
            "your conclusion."
        ),
        llm=llm,
        verbose=True,
    )


def create_strategist_task(agent: Agent, question: str, context_tasks: list[Task]) -> Task:
    return Task(
        description=(
            f"Using the Quant, Sentiment, and Compliance Agents' outputs provided "
            f"as context, answer this question with a structured recommendation: "
            f"{question}"
        ),
        expected_output=RECOMMENDATION_FORMAT,
        agent=agent,
        context=context_tasks,
    )
