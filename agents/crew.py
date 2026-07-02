"""
CrewAI orchestration wiring all four agents together: Quant, Sentiment,
and Compliance run independently (Process.sequential), then the
Strategist synthesizes all three via CrewAI's Task.context chaining.

LLM backend: a single shared gemini-2.5-flash instance (temperature=0)
passed identically to every agent -- see chains/langchain_pipelines.py for
why this model was chosen (quota stability after gemini-flash-latest's
free-tier quota was exhausted during Phase 5 testing) and the documented
fallback order (Gemini 3 Flash, then Gemini 2.5 Flash Lite, then Gemini
3.5 Flash as a last resort) if this model's own quota is ever exhausted.

The Compliance Agent's task hard-codes its topic ("Minimum Public
Shareholding compliance") rather than letting the agent choose one freely
-- per the Phase 5 query-narrowness finding, a broad/compound topic risks
a false grounding decline, and this specific topic is already verified to
ground correctly.

Rate limiting -- two prior end-to-end attempts, in order:
    1. A first attempt failed with 429 RESOURCE_EXHAUSTED on gemini-2.5-flash's
       5 requests/minute free-tier limit -- CrewAI's built-in tenacity retry
       fired faster than the API's requested wait, repeatedly hitting the
       same per-minute window.
    2. Adding a 15s delay via Crew's task_callback (between tasks only)
       still failed: the Compliance Agent's task alone makes 3 back-to-back
       Gemini calls across TWO different client libraries (CrewAI's own
       agent-loop calls, plus its compliance_research tool's own internal
       call via chains/langchain_pipelines.py's answer_question()) with no
       gap between them -- a task-level delay can't help with an overrun
       that happens *within* a single task.
The current fix, verified against crewai's source with zero live calls
before implementing (see agents/rate_limiter.py and the three tools'
result_as_answer=True): RateLimitedLLM wraps every crewai-originated call
via .call() (confirmed the single entry point all of crewai's internal
Gemini calls go through), and chains/langchain_pipelines.py separately
consults the same shared rate_limiter.wait_for_rate_limit() before its own
call -- so every real Gemini call anywhere in the process is spaced by a
guaranteed minimum interval, regardless of which client made it or how
many calls a given task turns out to need. This supersedes and replaces
the earlier task_callback-based inter-task delay, which is redundant once
every individual call is already spaced correctly.
"""

import sys

from crewai import LLM, Crew, Process, Task

from compliance_agent import create_compliance_agent
from quant_agent import create_quant_agent
from rate_limiter import wait_for_rate_limit
from sentiment_agent import create_sentiment_agent
from strategist_agent import create_strategist_agent, create_strategist_task

MODEL_NAME = "gemini-2.5-flash"


class RateLimitedLLM(LLM):
    """Wraps every call this LLM instance makes with the shared rate
    limiter -- see module docstring and agents/rate_limiter.py."""

    def call(self, *args, **kwargs):
        wait_for_rate_limit()
        return super().call(*args, **kwargs)


def build_crew(llm: LLM, task_callback=None) -> tuple[Crew, list[Task]]:
    """task_callback (optional): passed straight through to Crew() for UI
    progress reporting (e.g. app/dashboard.py updates a live status line
    per completed task) -- unrelated to the rate-limiting fix described
    above. The task_callback-based *rate limiting* delay was removed as
    redundant; this is a distinct, optional use of the same CrewAI hook
    for a different purpose, and defaults to None so crew.py's own
    __main__ run below is unaffected."""
    quant_agent = create_quant_agent(llm)
    sentiment_agent = create_sentiment_agent(llm)
    compliance_agent = create_compliance_agent(llm)
    strategist_agent = create_strategist_agent(llm)

    quant_task = Task(
        description=(
            "Call the quant_analysis tool with ticker='{ticker}' and report its "
            "complete output verbatim, including the honest Phase 1 caveat."
        ),
        expected_output="The complete quant_analysis tool output for {ticker}.",
        agent=quant_agent,
    )
    sentiment_task = Task(
        description=(
            "Call the sentiment_analysis tool with ticker='{ticker}' and report "
            "its complete output verbatim, including any low-confidence warning."
        ),
        expected_output="The complete sentiment_analysis tool output for {ticker}.",
        agent=sentiment_agent,
    )
    compliance_task = Task(
        description=(
            "Call the compliance_research tool with ticker='{ticker}' and "
            "topic='Minimum Public Shareholding compliance', and report its "
            "complete output verbatim, including citations or the decline "
            "statement."
        ),
        expected_output="The complete compliance_research tool output for {ticker}.",
        agent=compliance_agent,
    )
    strategist_task = create_strategist_task(
        strategist_agent,
        question="{question}",
        context_tasks=[quant_task, sentiment_task, compliance_task],
    )

    tasks = [quant_task, sentiment_task, compliance_task, strategist_task]
    crew = Crew(
        agents=[quant_agent, sentiment_agent, compliance_agent, strategist_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        task_callback=task_callback,
    )
    return crew, tasks


if __name__ == "__main__":
    # Real GDELT headline text (surfaced verbatim by the Sentiment Agent) can
    # contain non-cp1252 characters (e.g. the Rupee sign) -- Windows' default
    # console codepage can't encode these and crashes print(). Force UTF-8.
    sys.stdout.reconfigure(encoding="utf-8")

    llm = RateLimitedLLM(model=MODEL_NAME, temperature=0)
    crew, tasks = build_crew(llm)

    result = crew.kickoff(inputs={
        "ticker": "RELIANCE.NS",
        "question": "Should I be concerned about RELIANCE.NS's exposure given recent regulatory and market developments?",
    })

    print("\n" + "=" * 80)
    print("FULL AGENT HANDOFF TRACE")
    print("=" * 80)
    for i, task in enumerate(tasks, start=1):
        print(f"\n--- Task {i}: {task.agent.role} ---")
        print(task.output.raw if task.output else "(no output recorded)")

    print("\n" + "=" * 80)
    print("FINAL STRATEGIST OUTPUT")
    print("=" * 80)
    print(result.raw)
