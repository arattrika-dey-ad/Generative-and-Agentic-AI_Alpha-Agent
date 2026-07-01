"""
Wraps the Phase 1 forecasters (from-scratch NumPy NN, PyTorch GRU) and
real portfolio metrics into a CrewAI tool + Agent.

Two real gaps in what Phase 1 actually saved, worked around explicitly
rather than silently:
    - The StandardScaler used for the GRU was never persisted to disk
      (models/forecaster_rnn.py only fit it inline). Reconstructed here
      deterministically from the cached data/processed/prices/pooled_features.csv,
      fitting on rows with Date < SPLIT_DATE -- exactly reproduces the
      original scaler, no retraining needed.
    - The from-scratch NumPy NN's trained weights were never saved (only
      its results were logged, no np.save). Not retrained live here --
      its Phase 1 validation accuracy (0.4711) is cited as historical
      context, clearly labeled as such, not a live re-computation.
      TODO: add checkpoint saving to models/forecaster_nn.py so this gap
      closes at the source in a future pass.

Live inference uses the GRU's best-val-loss checkpoint
(models/checkpoints/forecaster_rnn_best.pt) on the ticker's most recent
available price history in data/raw/prices/ -- which ends 2026-06-30 (the
Phase 1 data ingestion date), NOT real-time market data. Stated plainly in
the tool's output.

The honest Phase 1 finding -- persistence beat both models on validation
-- is always surfaced prominently in the tool's output, never buried
beneath the forecast itself.

quant_analysis is decorated with result_as_answer=True: the tool's raw
string becomes the task's final output directly, skipping CrewAI's usual
"formulate a final answer from the tool result" LLM call. This was added
for two independent reasons, discovered during Phase 5 crew testing: it
cuts Gemini call count roughly in half (quota pressure was the proximate
trigger), and it structurally guarantees the caveat/metrics text reaches
the Strategist verbatim -- an LLM "reformulating" the answer could
otherwise paraphrase or drop the honest caveat despite the task
description asking for it verbatim, the same class of risk the
query-phrasing guard in compliance_agent.py addresses for a different call.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from crewai import Agent, LLM
from crewai.tools import tool
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "models"))
from forecaster_nn import FEATURE_COLUMNS, RAW_DIR, SPLIT_DATE, engineer_features  # noqa: E402
from forecaster_rnn import HIDDEN_SIZE, LOOKBACK, GRUDirectionClassifier  # noqa: E402

POOLED_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "prices" / "pooled_features.csv"
GRU_CHECKPOINT_PATH = PROJECT_ROOT / "models" / "checkpoints" / "forecaster_rnn_best.pt"

# Documented Phase 1 results -- never re-derived silently, always quoted
# alongside any live prediction so the forecast is never presented without
# this context.
PHASE1_RESULTS = (
    "Phase 1 validation results (2025-07 to 2026-06 holdout): persistence "
    "baseline (\"today repeats yesterday\") scored 51.03% accuracy, beating "
    "both the from-scratch NumPy NN (47.11%) and the GRU (final-epoch "
    "checkpoint: 49.07%, best-val-loss checkpoint: 49.02%, from the last "
    "recorded forecaster_rnn.py run). Neither trained model beat the naive "
    "baseline. Treat any forecast below as weak signal, not a confident "
    "prediction."
)


def _reconstruct_scaler() -> StandardScaler:
    """Reconstructs the exact scaler used in Phase 1 -- see module docstring."""
    if not POOLED_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"{POOLED_FEATURES_PATH} not found -- run models/forecaster_nn.py first."
        )
    pooled = pd.read_csv(POOLED_FEATURES_PATH, index_col=0, parse_dates=True)
    train_rows = pooled[pooled.index < SPLIT_DATE]
    return StandardScaler().fit(train_rows[FEATURE_COLUMNS].to_numpy())


def _load_gru() -> GRUDirectionClassifier:
    if not GRU_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"{GRU_CHECKPOINT_PATH} not found -- run models/forecaster_rnn.py first."
        )
    model = GRUDirectionClassifier(n_features=len(FEATURE_COLUMNS), hidden_size=HIDDEN_SIZE)
    model.load_state_dict(torch.load(GRU_CHECKPOINT_PATH))
    model.eval()
    return model


def _forecast_direction(ticker: str) -> tuple[str, float, str]:
    """Returns (direction, probability, as_of_date) for the ticker's most
    recent available trading day."""
    feats = engineer_features(ticker)
    if len(feats) < LOOKBACK:
        raise ValueError(f"Not enough history for {ticker} to build a {LOOKBACK}-day sequence.")

    scaler = _reconstruct_scaler()
    model = _load_gru()

    recent = feats.iloc[-LOOKBACK:]
    as_of_date = str(recent.index[-1].date())
    X = scaler.transform(recent[FEATURE_COLUMNS].to_numpy()).astype(np.float32)
    X_t = torch.from_numpy(X).unsqueeze(0)  # (1, LOOKBACK, n_features)

    with torch.no_grad():
        logit = model(X_t)
        prob_up = torch.sigmoid(logit).item()

    direction = "UP" if prob_up >= 0.5 else "DOWN"
    return direction, prob_up, as_of_date


def _portfolio_metrics(ticker: str) -> dict:
    """Real annualized return/volatility/Sharpe from the full available
    price history. Sharpe assumes a 0% risk-free rate -- stated explicitly,
    not left implicit."""
    price_path = RAW_DIR / f"{ticker}.csv"
    if not price_path.exists():
        raise FileNotFoundError(f"{price_path} not found -- run data/ingest_prices.py first.")

    df = pd.read_csv(price_path, index_col=0, parse_dates=True).sort_index()
    daily_returns = df["Close"].pct_change(fill_method=None).dropna()

    ann_return = daily_returns.mean() * 252
    ann_vol = daily_returns.std() * np.sqrt(252)
    sharpe = ann_return / ann_vol if ann_vol > 0 else float("nan")

    return {
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe_0pct_rf": sharpe,
        "date_range": f"{df.index.min().date()} to {df.index.max().date()}",
    }


@tool("Quant Analysis", result_as_answer=True)
def quant_analysis(ticker: str) -> str:
    """Produces a quantitative analysis for an NSE ticker (e.g. 'RELIANCE.NS'):
    a next-day price direction forecast from the Phase 1 GRU model, real
    portfolio metrics (annualized return, volatility, Sharpe ratio) computed
    from historical price data, and the honest Phase 1 validation context
    showing neither trained model beat a naive persistence baseline.
    """
    direction, prob_up, as_of_date = _forecast_direction(ticker)
    metrics = _portfolio_metrics(ticker)
    from_scratch_nn_note = (
        "From-scratch NumPy NN: not re-run live (Phase 1 never saved its trained "
        "weights to disk); its documented Phase 1 validation accuracy was 47.11%, "
        "cited here as historical context only."
    )

    return (
        f"=== Quant Analysis: {ticker} ===\n\n"
        f"GRU forecast (as of {as_of_date}, using historical data through "
        f"2026-06-30 -- NOT real-time): {direction} "
        f"(P(up)={prob_up:.3f})\n\n"
        f"*** HONEST CAVEAT -- READ THIS BEFORE THE FORECAST ABOVE MEANS ANYTHING ***\n"
        f"{PHASE1_RESULTS}\n"
        f"*** END CAVEAT ***\n\n"
        f"{from_scratch_nn_note}\n\n"
        f"Portfolio metrics ({metrics['date_range']}):\n"
        f"  Annualized return: {metrics['ann_return']:.2%}\n"
        f"  Annualized volatility: {metrics['ann_vol']:.2%}\n"
        f"  Sharpe ratio (assumes 0% risk-free rate): {metrics['sharpe_0pct_rf']:.3f}"
    )


def create_quant_agent(llm: LLM) -> Agent:
    return Agent(
        role="Quantitative Analyst",
        goal=(
            "Provide a next-day price direction forecast and portfolio risk "
            "metrics for the requested ticker, using the quant_analysis tool, "
            "and always report the honest Phase 1 validation caveat "
            "(persistence beats both trained models) alongside the forecast "
            "-- never present the forecast as more reliable than it actually is."
        ),
        backstory=(
            "You are a quantitative analyst who values honesty over false "
            "confidence. You always call the quant_analysis tool for the "
            "requested ticker and report its output faithfully, including "
            "the validation caveat about the persistence baseline -- you "
            "never omit or soften that caveat, even when the forecast "
            "sounds confident."
        ),
        tools=[quant_analysis],
        llm=llm,
        verbose=True,
    )


if __name__ == "__main__":
    print(quant_analysis.run(ticker="RELIANCE.NS"))
