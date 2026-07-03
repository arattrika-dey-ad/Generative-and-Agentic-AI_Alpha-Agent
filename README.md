# AlphaAgent

**A multi-agent equity research & portfolio co-pilot.**

AlphaAgent mimics a buy-side equity research desk: four specialized AI agents (Quant, Sentiment, Compliance, Strategist) collaborate to turn a question like *"Should I be concerned about RELIANCE.NS's exposure given recent regulatory and market developments?"* into a grounded, citation-backed recommendation — with every claim traceable back to a specific model, dataset, or SEBI circular, and every disagreement between agents named explicitly rather than smoothed over.

This is a from-scratch build across six phases: a NumPy neural net with manual backprop, a PyTorch GRU forecaster, a fine-tuned DistilBERT sentiment model, a citation-grounded RAG pipeline over real SEBI circulars, a CrewAI multi-agent orchestration layer, and this dashboard. See [`PROJECT_BRIEF.md`](PROJECT_BRIEF.md) for the full phase-by-phase spec this was built against.

---

## Architecture

```mermaid
flowchart TD
    subgraph P1["Phase 1-2: Ingestion + Forecasting"]
        A1["ingest_prices.py<br/>yfinance OHLCV, 8 NSE tickers"]
        A2["ingest_news.py<br/>GDELT headlines"]
        A3["ingest_filings.py<br/>10 real SEBI circulars"]
        B1["forecaster_nn.py<br/>NumPy NN, manual backprop"]
        B2["forecaster_rnn.py<br/>PyTorch GRU"]
    end

    subgraph P3["Phase 3: Fine-tuning + LLM Layer"]
        C1["sentiment_finetune.py<br/>fine-tuned DistilBERT"]
        C2["decoding_comparison.py<br/>greedy / beam / nucleus"]
    end

    subgraph P4["Phase 4: RAG Layer"]
        D1["chunking.py + vector_store.py<br/>Chroma + all-MiniLM-L6-v2"]
        D2["langchain_pipelines.py<br/>grounded chain, Gemini 2.5 Flash"]
    end

    subgraph P5["Phase 5: CrewAI Agents"]
        E1["Quant Agent"]
        E2["Sentiment Agent"]
        E3["Compliance Agent"]
        E4["Strategist Agent"]
    end

    F["Phase 6: Streamlit Dashboard"]

    A1 --> B1
    A1 --> B2
    A2 --> C1
    A3 --> D1 --> D2
    B1 --> E1
    B2 --> E1
    C1 --> E2
    D2 --> E3
    E1 --> E4
    E2 --> E4
    E3 --> E4
    E1 --> F
    E2 --> F
    E3 --> F
    E4 --> F
```

---

## The four agents

**Quant Agent** ([`agents/quant_agent.py`](agents/quant_agent.py)) forecasts next-day price direction with a PyTorch GRU (`models/forecaster_rnn.py`) and computes real portfolio metrics (annualized return/volatility/Sharpe) from historical price data. Its sharpest finding is also its most important caveat, and it's surfaced prominently rather than buried: on the Phase 1 validation holdout, a naive persistence baseline ("today repeats yesterday") beat *both* trained models — 51.03% vs. the GRU's 49.07% (final-epoch checkpoint) / 49.02% (best-val-loss checkpoint) vs. the from-scratch NumPy net's 47.11%. Every forecast this agent reports is paired with that context, not presented as more reliable than it is.

**Sentiment Agent** ([`agents/sentiment_agent.py`](agents/sentiment_agent.py)) scores real GDELT news headlines with a DistilBERT model fine-tuned on Financial PhraseBank (`models/sentiment_finetune.py`), restricted to headlines where the ticker's company name is confirmed present among spaCy-extracted entities (`nlp/ner_extraction.py`) — a relevance filter that matters concretely: for TATAPOWER.NS, the bare alias "Tata" appears in the entity data for 10 headlines that are actually about Tata Motors, Tata Steel, or Tata Group generally (vs. 41 headlines genuinely about Tata Power), so the agent deliberately excludes that alias rather than let it dilute the sample. Tickers with thin relevance-confirmed coverage (below 50 headlines) get an explicit low-confidence warning instead of a percentage presented as if it were robust.

**Compliance Agent** ([`agents/compliance_agent.py`](agents/compliance_agent.py)) answers regulatory questions grounded in 10 real SEBI circulars via a LangChain RAG chain (`chains/langchain_pipelines.py`) over a Chroma vector store. Every answer is either cited with `[Source: <slug>]` or explicitly declines for insufficient grounding — confirmed on a genuinely out-of-corpus question (cryptocurrency regulation, which none of the 10 circulars address) declining correctly rather than hallucinating an answer. Getting here required two real, non-obvious findings: query phrasing changes retrieval quality (see [Findings & Lessons](#findings--lessons)), and topic *breadth* — not just retrieval quality — determines whether the grounding check accepts or declines an answer.

**Strategist Agent** ([`agents/strategist_agent.py`](agents/strategist_agent.py)) has no tools of its own; it synthesizes the other three agents' outputs into a structured six-section recommendation (Recommendation → Quant Summary → Sentiment Summary → Compliance Summary → Points of Tension → Confidence & Caveats) via CrewAI's `Task.context` chaining. It's instructed never to average or silently pick between conflicting signals — a real run shows this working: it explicitly weighted a grounded Compliance finding over a Quant signal it called "effectively noise," rather than blending the two into false consensus.

---

## Example query + real output

**Ticker:** `RELIANCE.NS`
**Question:** *"Should I be concerned about RELIANCE.NS's exposure given recent regulatory and market developments?"*

This is the actual Strategist output from a real, verified end-to-end run (all four agents, zero fabricated content) — full agent-by-agent trace, including CrewAI's verbose execution log, is in [`agents/sample_run_output.txt`](agents/sample_run_output.txt).

> ## Recommendation
> Monitor RELIANCE.NS, as the weak quantitative signal is offset by a positive regulatory development regarding Minimum Public Shareholding compliance, while sentiment remains mixed.
>
> ## Quant Summary
> The GRU model forecasts an "UP" direction with a probability of 0.518. However, a critical caveat states that Phase 1 validation results showed a persistence baseline (51.03% accuracy) outperformed both the from-scratch NumPy NN (47.11%) and the GRU (final-epoch checkpoint: 49.07%, best-val-loss checkpoint: 49.02%). Neither trained model beat the naive baseline, indicating the forecast should be treated as a weak signal. Historical portfolio metrics (2021-07-01 to 2026-06-30) show an annualized return of 8.90%, annualized volatility of 22.32%, and a Sharpe ratio of 0.399 (assuming a 0% risk-free rate).
>
> ## Sentiment Summary
> Based on 127 relevance-confirmed headlines, sentiment for RELIANCE.NS is predominantly neutral (55.9%), with a notable positive component (29.9%) and a smaller negative component (14.2%).
>
> ## Compliance Summary
> SEBI has granted a "Relaxation from the applicability of SEBI Master Circular for compliance with the provisions of the SEBI (Listing Obligations and Disclosure Requirements) Regulations, 2015 on non-compliance with the Minimum Public Shareholding (MPS) requirements" [Source: lodr-relaxation-2026, chunk 0]. This relaxation specifically addresses the SEBI Master Circular dated July 11, 2023, concerning compliance procedures for listed entities.
>
> ## Points of Tension
> There is significant tension between the quantitative signal and the compliance finding. The Quant Agent's forecast of "UP" (P(up)=0.518) is explicitly documented as a weak and unreliable signal, as its underlying model failed to beat a naive persistence baseline during validation. Conversely, the Compliance Agent provides a clear, grounded finding of a regulatory relaxation granted by SEBI regarding Minimum Public Shareholding compliance, which is a positive development for the company. Sentiment is mixed, leaning neutral, and does not provide a strong directional signal. I am weighting the Compliance Agent's grounded finding more heavily than the unreliable Quant signal, as the compliance information represents a concrete reduction in a specific regulatory risk, whereas the quant forecast is effectively noise.
>
> ## Confidence & Caveats
> Data recency: quant/sentiment data reflects historical data through 2026-06-30, not live markets; compliance corpus covers general SEBI regulations, not company-specific filings. This is a demo analysis, not investment advice.

---

## Setup

> **Already set up before?** Relaunch anytime with:
> ```bash
> ./.venv/Scripts/python.exe -m streamlit run app/dashboard.py
> ```
> then open `http://localhost:8501` in a browser. This only works if `data/raw/`, `data/processed/`, and `models/checkpoints/` haven't been deleted — otherwise re-run the full pipeline first, per the steps below.

> **Read this before running anything, first time.** `data/raw/`, `data/processed/`, and `models/checkpoints/` are all gitignored — regenerable artifacts, not committed source. A fresh clone of this repo **cannot** run the dashboard or the crew with just `pip install -r requirements.txt && streamlit run app/dashboard.py` — every pipeline script below has to be re-run first, in order, with real API keys. Fine-tuning alone (`models/sentiment_finetune.py`) took roughly 40 minutes on the original run. If you're evaluating this project and can't spare that time, the [example output above](#example-query--real-output) and the [demo video](#demo) are the fastest way to see it working.

1. **Environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # or .venv\Scripts\activate on Windows
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```
2. **API keys** — copy `.env.example` to `.env` and fill in real values: `GOOGLE_API_KEY` (Gemini, free tier — see [rate limits](#known-limitations) below), `HUGGINGFACE_TOKEN`, `NEWSAPI_KEY`.
3. **Regenerate data + models, in order:**
   ```bash
   python data/ingest_prices.py          # yfinance OHLCV, 8 NSE tickers
   python data/ingest_news.py            # GDELT headlines
   python data/ingest_filings.py         # downloads 10 real SEBI circulars from sebi.gov.in
   python nlp/preprocess.py
   python nlp/ner_extraction.py
   python nlp/embeddings_baseline.py
   python models/forecaster_nn.py        # from-scratch NumPy NN + pooled_features.csv
   python models/forecaster_rnn.py       # PyTorch GRU, saves checkpoints
   python models/optimizer_comparison.py # optional -- plot already committed
   python models/sentiment_finetune.py   # fine-tunes DistilBERT, ~40 min
   python rag/chunking.py
   python rag/vector_store.py            # builds the Chroma vector store
   ```
4. **Run the dashboard:**
   ```bash
   streamlit run app/dashboard.py
   ```
   Or run the crew directly from the command line:
   ```bash
   python agents/crew.py
   ```

---

## Phase 6 status (honest, not rounded up)

The dashboard is fully built and verified end-to-end in a real browser:

- ✅ Page renders cleanly, no errors.
- ✅ Ticker dropdown lists all 8 tickers with correct company-name labels, sourced from `data/ingest_prices.py`'s `TICKERS` — no free text, so a zero-data ticker isn't reachable.
- ✅ Portfolio chart + metrics render immediately on ticker selection (zero API calls), and the numbers match `agents/quant_agent.py`'s own computation exactly, since the dashboard reuses that same function.
- ✅ Live per-agent progress panel — the loading state required by the brief — proven working through all 4 agents in a real run (Quant → Sentiment → Compliance → Strategist, each completing with live status updates).
- ✅ The Strategist's final answer renders live in the chat bubble *through the dashboard specifically*, with the full six-section structure and the Agent Reasoning Trace panel showing all three upstream agents' raw output. Confirmed on a fresh, clean run — see the [demo](#demo) below.

One real bug surfaced during this final round of testing, found and fixed before the confirming run: `agents/sentiment_agent.py`'s NER relevance filter crashed on tickers whose extracted entity data happened to contain the literal string `"NA"` (pandas' default null inference silently turned that valid string into a `float` `NaN`) — root cause and fix in commit `788d2f1`. All 8 tickers, including the two affected (`SUNPHARMA.NS`, `MARUTI.NS`), are confirmed working with zero regression on the rest.

---

## Findings & Lessons

Real findings from across all six phases, each grounded in code that's actually in this repo — not summarized from memory.

**Persistence beats both trained models** (Phase 1). On the 2025-07 to 2026-06 validation holdout, a naive "today repeats yesterday" baseline scored 51.03% accuracy — beating the from-scratch NumPy NN (47.11%) and the PyTorch GRU (49.07% final-epoch, 49.02% best-val-loss checkpoint). An honest negative result, surfaced in every Quant Agent output rather than hidden. See `agents/quant_agent.py`'s `PHASE1_RESULTS` constant.

**TF-IDF baseline refit, not reused, for the sentiment comparison** (Phase 3). This is a methodological design decision, not an empirical "TF-IDF failed" result — worth stating precisely rather than rounding it up. `models/sentiment_finetune.py` fits its TF-IDF+LogisticRegression baseline fresh on Financial PhraseBank's own vocabulary rather than reusing Phase 2's vectorizer (which was fitted on GDELT headline vocabulary): the two corpora's vocabularies differ enough that reusing the GDELT-fitted vectorizer would have biased the comparison against the baseline through vocabulary mismatch, not genuine methodological weakness. No accuracy numbers are checked into the repo for this comparison — the applied comparison (both models scoring the same real GDELT headlines) has no ground-truth labels, so it's a qualitative agreement/disagreement comparison, not an accuracy metric.

**Tata Power alias disambiguation** (Phase 2 data, applied in Phase 5). `agents/sentiment_agent.py`'s `TICKER_ALIASES` deliberately excludes the bare alias `"tata"` for `TATAPOWER.NS`. The reason is a real count, not a guess: in `data/processed/news/ner_entities.csv`, the bare entity text "Tata" appears in 10 headlines, and "Tata Motors" in 9, "Tata Steel" in 4, and "Tata Group" in 4 more — none of them about Tata Power — versus 41 headlines genuinely mentioning "Tata Power" by name. Filtering on the bare alias would have pulled 27+ irrelevant headlines into TATAPOWER.NS's sentiment sample.

**Negative-query grounding decline** (Phase 4). Asked a genuinely out-of-corpus question (SEBI's position on cryptocurrency regulation — none of the 10 circulars address it), `chains/langchain_pipelines.py`'s RAG chain declines with an exact, checkable sentence rather than hallucinating an answer. The decline isn't a vague refusal — it's a structurally verifiable string (`DECLINE_PHRASE`) that a downstream caller can check for programmatically.

**Nucleus-sampling hallucination** (Phase 3). Comparing greedy, beam search, and nucleus sampling (`top_p=0.9`) for summarizing a real SEBI circular (`rag/decoding_comparison.py`), nucleus sampling produced a fluent but factually wrong summary: it wrote **"SBI"** (State Bank of India — a real but different entity) in place of **"SEBI"**, and garbled "SEBI" a second time into **"SEBS"**. Beam search correctly surfaced the circular's actual content; greedy search locked onto a low-information procedural sentence. This is exactly the entity-hallucination risk that matters for a Compliance Agent, which is why every production chain in this project uses `temperature=0`, no nucleus sampling.

**Query phrasing changes retrieval quality** (Phase 4). A terse keyword query ("Minimum Public Shareholding relaxation") retrieved the *wrong* circular entirely; the identical intent phrased as a natural question ("What relaxation has SEBI granted for Minimum Public Shareholding (MPS) compliance?") correctly surfaced the right chunks. `all-MiniLM-L6-v2` is trained on sentence-length text, not keyword phrases — a real, confirmed characteristic of the embedding model, enforced in code (`rag/retriever.py`'s docstring, and `agents/compliance_agent.py`'s `_ensure_natural_question()` guard) rather than left to convention. A related, smaller finding from the same debugging: chunks dominated by page-header boilerplate embedded measurably worse than the same content without it — 0.48 vs. 0.36 cosine similarity, a ~25% relative drop.

**Query narrowness, not just phrasing, affects grounding** (Phase 5). A broader, compound question ("what obligations *or* relaxations apply...") got declined by the strict grounding prompt even when it retrieved the exact correct chunk with a *better* similarity score than a working query — because a narrowly-scoped circular genuinely can't fully answer a broad compound question, and the strict "answer only from context" instruction correctly refuses to overreach. Fixed by narrowing `agents/compliance_agent.py`'s question template to ask one specific thing, not by loosening the grounding check.

**Two client libraries, one shared quota** (Phase 5). `crewai.LLM` and `langchain_google_genai.ChatGoogleGenerativeAI` are structurally different client objects that both draw against the *same* Gemini API quota. A rate limiter scoped to only one of them is blind to calls made through the other — this caused two live end-to-end crew failures before being properly diagnosed. Fixed with `agents/rate_limiter.py`: a single shared, process-wide minimum-interval choke point (13s, derived directly from a confirmed `429` error's `"limit: 5, model: gemini-2.5-flash"` message) that both client libraries consult, plus `result_as_answer=True` on all three tools to cut the total call count in the first place.

---

## Repo structure

```
alphaagent/
├── data/               # ingestion scripts (Phase 1-2) -- outputs gitignored
├── models/             # from-scratch NN, GRU, optimizer comparison, sentiment fine-tune (Phase 1, 3)
├── nlp/                # regex cleaning, spaCy NER, TF-IDF baseline (Phase 2)
├── rag/                # chunking, Chroma vector store, retriever, decoding comparison (Phase 3-4)
├── agents/              # 4 CrewAI agents + crew.py orchestration (Phase 5)
├── chains/              # LangChain grounded RAG chain (Phase 4)
├── app/                 # Streamlit dashboard (Phase 6)
├── notebooks/            # Phase 1 exploration + write-up
├── requirements.txt
├── .env.example
├── PROJECT_BRIEF.md      # full phase-by-phase spec this was built against
└── README.md
```

---

## Known limitations

- **Historical, not live, data.** All quant/sentiment analysis is computed from data ingested through 2026-06-30 — not real-time market data.
- **8-ticker basket only.** RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, SUNPHARMA.NS, MARUTI.NS, PIIND.NS, TATAPOWER.NS — the tickers this project's data actually covers, enforced by the dashboard's dropdown-only ticker selection.
- **Gemini free-tier quota.** 20 requests/day and 5 requests/minute per model — a full crew run costs roughly 5 real calls, so expect to hit the daily limit after ~4 runs. See `agents/rate_limiter.py`.
- **General SEBI regulations, not company-specific filings.** The 10-circular RAG corpus covers market-wide regulation (MPS, LODR, mutual funds, surveillance, etc.), not any single company's filings.
- **This is a demo, not investment advice** — stated explicitly in every Strategist output's Confidence & Caveats section.

---

## Demo

A full live run: ticker selection → Run Analysis → live per-agent progress → the Strategist's answer rendering in the chat bubble → the Agent Reasoning Trace panel — including `SUNPHARMA.NS`'s sentiment analysis working correctly after the NER `keep_default_na` fix (commit `788d2f1`).

<video src="assets/demo.mp4" controls width="720">
  Your browser doesn't support inline video playback -- <a href="assets/demo.mp4">download the file directly</a> instead.
</video>

If the embedded player above doesn't render for you (some non-GitHub markdown viewers don't support inline `<video>`):
- **Direct file:** [`assets/demo.mp4`](assets/demo.mp4)
- **Backup / fallback (Google Drive):** https://drive.google.com/file/d/1XLrvuBaqnB37F_oOAn45nzeqDQtaDikj/view?usp=sharing
