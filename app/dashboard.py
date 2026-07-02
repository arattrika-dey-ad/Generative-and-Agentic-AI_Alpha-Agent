"""
Streamlit dashboard for AlphaAgent: a chat interface to query the
Strategist Agent, a live agent reasoning trace panel, and a portfolio
price chart -- the Phase 6 deliverable per PROJECT_BRIEF.md.

Ticker selection is a dropdown restricted to data.ingest_prices.TICKERS
(the actual 8-ticker basket this project's data covers), labeled with real
company names from data.ingest_news.TICKER_QUERIES -- not free text. This
eliminates the "user tries a ticker with zero data behind it" failure mode
structurally, the same reuse-the-single-source-of-truth pattern
agents/compliance_agent.py already established for TICKER_QUERIES.

Wiring: imports agents.crew.build_crew()/RateLimitedLLM directly and calls
crew.kickoff() in-process on button click -- no subprocess. agents/
rate_limiter.py's module-level timer persists for the lifetime of this
Streamlit server process, so successive runs across different user
interactions are still correctly throttled, not just calls within one run.

Loading state: build_crew()'s optional task_callback parameter (added in
this phase specifically for this dashboard, see agents/crew.py) drives a
live per-agent status line during the ~60-90s a full run takes under the
free-tier rate limit, instead of one opaque spinner for the whole
duration.

Portfolio chart renders immediately on ticker selection, independent of
whether an analysis has been run -- it's a local CSV read
(data/raw/prices/<ticker>.csv) via the same _portfolio_metrics() helper
agents/quant_agent.py already uses, so the numbers shown here always match
what the Quant Agent reports -- zero Gemini calls, so the page has
something live before the expensive part runs.

Known limitation (documented, not silently hidden): data/raw/,
data/processed/, and models/checkpoints/ are all gitignored, so a fresh
clone of this repo cannot run this dashboard until Phases 1-4's pipelines
have been re-run to regenerate those artifacts -- see README.md.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "agents"))
sys.path.insert(0, str(PROJECT_ROOT / "data"))

from crew import MODEL_NAME, RateLimitedLLM, build_crew  # noqa: E402
from ingest_news import TICKER_QUERIES  # noqa: E402
from ingest_prices import TICKERS  # noqa: E402
from quant_agent import RAW_DIR, _portfolio_metrics  # noqa: E402

st.set_page_config(page_title="AlphaAgent", page_icon="\U0001F4C8", layout="wide")

DEFAULT_QUESTION = (
    "Should I be concerned about {ticker}'s exposure given recent "
    "regulatory and market developments?"
)


def _ticker_label(ticker: str) -> str:
    return f"{ticker} -- {TICKER_QUERIES.get(ticker, ticker)}"


def _reset_question_default() -> None:
    st.session_state.question_input = DEFAULT_QUESTION.format(ticker=st.session_state.ticker_select)


with st.sidebar:
    st.header("AlphaAgent")
    ticker = st.selectbox(
        "Ticker",
        TICKERS,
        format_func=_ticker_label,
        key="ticker_select",
        on_change=_reset_question_default,
    )
    if "question_input" not in st.session_state:
        st.session_state.question_input = DEFAULT_QUESTION.format(ticker=ticker)
    question = st.text_input("Question for the Strategist", key="question_input")
    run_clicked = st.button("Run Analysis", type="primary")
    st.caption(
        "Each analysis makes several real Gemini API calls across 4 "
        "agents, spaced by the free-tier rate limit "
        "(agents/rate_limiter.py) -- expect roughly 60-90 seconds per run."
    )
    st.caption(
        "Note: the Quant, Sentiment, and Compliance Agents always analyze "
        "the selected ticker directly; your question shapes how the "
        "Strategist synthesizes their findings, not what data they "
        "retrieve."
    )

st.title("AlphaAgent")
st.caption("A multi-agent equity research & portfolio co-pilot")

st.subheader("\U0001F4AC Ask the Strategist")

if "result" not in st.session_state:
    st.session_state.result = None
    st.session_state.tasks = None
    st.session_state.result_question = None
    st.session_state.result_ticker = None

if run_clicked:
    status_box = st.empty()
    progress_lines: list[str] = []

    def _on_task_complete(task_output) -> None:
        # CrewAI's task_callback receives the TaskOutput, not the Task --
        # TaskOutput.agent is already the role string (verified via
        # crewai/tasks/task_output.py), not an Agent object.
        progress_lines.append(f"✓ {task_output.agent} complete")
        status_box.info("\n\n".join(progress_lines))

    with st.spinner(f"Running 4 agents for {ticker} (~60-90s expected)..."):
        try:
            llm = RateLimitedLLM(model=MODEL_NAME, temperature=0)
            crew, tasks = build_crew(llm, task_callback=_on_task_complete)
            result = crew.kickoff(inputs={"ticker": ticker, "question": question})
            st.session_state.result = result
            st.session_state.tasks = tasks
            st.session_state.result_question = question
            st.session_state.result_ticker = ticker
        except Exception as exc:
            st.error(f"Analysis failed: {exc}")
        finally:
            status_box.empty()

if st.session_state.result is not None:
    st.caption(f"Analysis for {st.session_state.result_ticker}")
    with st.chat_message("user"):
        st.write(st.session_state.result_question)
    with st.chat_message("assistant"):
        st.markdown(st.session_state.result.raw)

    st.subheader("\U0001F50D Agent Reasoning Trace")
    for task in st.session_state.tasks[:-1]:  # last task is the Strategist, already shown above
        with st.expander(task.agent.role):
            st.text(task.output.raw if task.output else "(no output recorded)")
else:
    st.info("Select a ticker and click **Run Analysis** to get a recommendation.")

st.subheader(f"\U0001F4C8 Portfolio Chart -- {ticker}")
price_path = RAW_DIR / f"{ticker}.csv"
if price_path.exists():
    price_df = pd.read_csv(price_path, index_col=0, parse_dates=True).sort_index()
    st.line_chart(price_df["Close"])

    metrics = _portfolio_metrics(ticker)
    col1, col2, col3 = st.columns(3)
    col1.metric("Annualized Return", f"{metrics['ann_return']:.2%}")
    col2.metric("Annualized Volatility", f"{metrics['ann_vol']:.2%}")
    col3.metric("Sharpe Ratio (0% RF)", f"{metrics['sharpe_0pct_rf']:.3f}")
    st.caption(f"Data range: {metrics['date_range']}")
else:
    st.warning(f"No price data found for {ticker} at {price_path} -- run data/ingest_prices.py first.")
