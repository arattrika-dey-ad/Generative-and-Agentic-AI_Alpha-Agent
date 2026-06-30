# AlphaAgent — Project Brief
**A multi-agent equity research & portfolio co-pilot**

This document is the single source of truth for this project. Read it fully before starting any phase. If anything here is ambiguous, ask before proceeding — do not guess or invent data, file structures, or scope.

---

## 1. What we're building

AlphaAgent is a multi-agent system that mimics a buy-side equity research desk. Specialized AI agents collaborate to produce a grounded, citation-backed investment recommendation:

- **Quant Agent** — forecasts price/volatility trends, computes portfolio metrics
- **Sentiment Agent** — scores news/filing tone for a given company
- **Compliance Agent** — checks claims/holdings against SEBI regulatory text (RAG-grounded)
- **Strategist Agent** — synthesizes the above into a final recommendation with citations

The end deliverable is a working local dashboard (Streamlit or Gradio) where a user can ask a question like *"Should I be concerned about [Company]'s exposure given its latest filing?"* and watch the agents reason through it, with every claim traceable to a source.

**Definition of done:** a working dashboard demo + a polished README with an architecture diagram. This is what gets shown to recruiters in a 5-minute live demo — prioritize getting this fully working over over-engineering any single component.

---

## 2. Repo structure

Create this structure exactly. Do not add extra top-level folders without asking first.

```
alphaagent/
├── data/
│   ├── ingest_prices.py
│   ├── ingest_news.py
│   ├── ingest_filings.py
│   ├── raw/
│   └── processed/
├── models/
│   ├── forecaster_nn.py
│   ├── forecaster_rnn.py
│   ├── optimizer_comparison.py
│   └── sentiment_finetune.py
├── nlp/
│   ├── preprocess.py
│   ├── ner_extraction.py
│   └── embeddings_baseline.py
├── rag/
│   ├── chunking.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── decoding_comparison.py
├── agents/
│   ├── quant_agent.py
│   ├── sentiment_agent.py
│   ├── compliance_agent.py
│   ├── strategist_agent.py
│   └── crew.py
├── chains/
│   └── langchain_pipelines.py
├── app/
│   └── dashboard.py
├── notebooks/
├── tests/
├── requirements.txt
├── .env.example
├── PROJECT_BRIEF.md      ← this file
└── README.md
```

---

## 3. Working agreement (read this before touching any code)

- **Show a plan before writing code for a new phase.** Don't silently jump ahead.
- **Ask before installing any package not already in `requirements.txt`.**
- **Ask before any destructive file operation** (overwriting processed data, deleting notebooks).
- **Never fabricate data.** If a data source is unavailable, say so and ask how to proceed — do not synthesize fake price/news/filing data and present it as real.
- **Checkpoint with a commit message suggestion after each phase** (even if git isn't wired up yet, write the message so it's ready).
- **Keep API keys out of code.** Use `.env` + `.env.example` with placeholder values only.
- **One phase at a time.** Complete and confirm Phase N before starting Phase N+1.

---

## 4. Build phases

### Phase 1 — Data + Forecasting
**Goal:** prove understanding of NN fundamentals before reaching for frameworks.

- [ ] `data/ingest_prices.py`: pull historical OHLCV for a small basket (5–10 stocks) via `yfinance`
- [ ] `models/forecaster_nn.py`: a neural network built from scratch using only NumPy (manual forward pass, backprop, gradient descent) — no PyTorch/TensorFlow. This is a deliberate "show the fundamentals" piece.
- [ ] `models/forecaster_rnn.py`: the real forecaster, built as a proper PyTorch `nn.Module` (LSTM or GRU) for next-day price direction or volatility
- [ ] `models/optimizer_comparison.py`: train the same RNN with SGD vs Adam, log loss curves, save comparison plot
- [ ] `notebooks/phase1_exploration.ipynb`: exploratory data analysis, forecaster training, optimizer comparison writeup with plots

**Exit criteria:** forecaster trains end-to-end on real data, optimizer comparison plot saved, notebook documents the from-scratch NN with a short explanation of backprop.

---

### Phase 2 — NLP Pipeline
**Goal:** clean, structured text data ready for downstream sentiment/RAG work.

- [ ] `data/ingest_news.py`: pull headlines via NewsAPI or GDELT for the same stock basket
- [ ] `data/ingest_filings.py`: download a seed set of public SEBI circulars (start from the manually-downloaded seed set in `data/raw/sebi_circulars/`)
- [ ] `nlp/preprocess.py`: regex cleaning, tokenization, lowercasing, stopword removal
- [ ] `nlp/ner_extraction.py`: spaCy NER — extract company names, regulatory bodies, dates from news/filings
- [ ] `nlp/embeddings_baseline.py`: TF-IDF baseline embeddings, set aside for later comparison against transformer embeddings

**Exit criteria:** clean structured datasets of news + filings exist in `data/processed/`, NER extraction demonstrably works on sample text, TF-IDF baseline is saved for later comparison.

---

### Phase 3 — Fine-tuning + LLM Layer
**Goal:** prove you can actually train/adapt a model, not just call an API.

- [ ] `models/sentiment_finetune.py`: fine-tune a small Hugging Face model (e.g. DistilBERT) on labeled financial headline sentiment (use a public dataset — e.g. Financial PhraseBank — do not fabricate labels)
- [ ] Compare TF-IDF baseline sentiment vs fine-tuned transformer sentiment — write up the difference
- [ ] `rag/decoding_comparison.py`: summarize a sample filing/news article with greedy, beam search, and nucleus sampling decoding — compare output quality, save examples for the README

**Exit criteria:** fine-tuned model saved/loadable, baseline-vs-fine-tuned comparison documented, decoding strategy comparison documented with example outputs.

---

### Phase 4 — RAG Layer
**Goal:** grounded, citation-backed Q&A over filings/circulars.

- [ ] `rag/chunking.py`: chunk SEBI circulars + filings into retrievable units
- [ ] `rag/vector_store.py`: embed chunks, store in FAISS or Chroma
- [ ] `rag/retriever.py`: retrieval function returning top-k relevant chunks + source metadata
- [ ] `chains/langchain_pipelines.py`: LangChain retrieval-augmented generation chain that always returns answers with source citations

**Exit criteria:** asking a regulatory question returns an answer that cites the specific circular/section it came from — no ungrounded claims.

---

### Phase 5 — Agentic Orchestration
**Goal:** the actual multi-agent system.

- [ ] `agents/quant_agent.py`: wraps the Phase 1 forecaster + portfolio metrics into an agent interface
- [ ] `agents/sentiment_agent.py`: wraps the Phase 3 fine-tuned sentiment model
- [ ] `agents/compliance_agent.py`: wraps the Phase 4 RAG pipeline
- [ ] `agents/strategist_agent.py`: synthesizes outputs from the other three agents into a final recommendation
- [ ] `agents/crew.py`: CrewAI orchestration wiring all four agents together with clear handoff logic
- [ ] Careful system prompts per agent — each agent's role, constraints, and citation requirements should be explicit

**Exit criteria:** asking the Strategist Agent a question triggers visible delegation to the other three agents, and the final answer is traceable back to each agent's contribution.

---

### Phase 6 — Dashboard + Polish
**Goal:** the thing recruiters actually see.

- [ ] `app/dashboard.py`: Streamlit or Gradio app — chat interface to query the Strategist Agent, portfolio charts, and a visible "agent reasoning trace" panel
- [ ] `README.md`: architecture diagram (can be a simple ASCII/Mermaid diagram), short description of each agent, example queries + outputs, setup instructions
- [ ] Record a short demo GIF/video if possible

**Exit criteria:** `streamlit run app/dashboard.py` (or Gradio equivalent) launches a working demo end-to-end with no manual intervention.

---

## 5. Must-include checklist (do not let any of these get silently skipped or stubbed)

- [ ] NN built from scratch in NumPy, showing backprop/gradient descent
- [ ] PyTorch `nn.Module` RNN/LSTM forecaster
- [ ] Optimizer comparison (SGD vs Adam) with plots
- [ ] Regex-based text cleaning pipeline
- [ ] NER via spaCy or NLTK
- [ ] TF-IDF baseline embeddings vs transformer embeddings comparison
- [ ] Fine-tuned Hugging Face model (not zero-shot API calls only)
- [ ] Decoding strategy comparison (greedy/beam/nucleus) on summarization
- [ ] RAG with FAISS/Chroma + citation tracing
- [ ] LangChain orchestration
- [ ] CrewAI multi-agent system with visible handoffs
- [ ] Streamlit or Gradio dashboard
- [ ] README with architecture diagram

---

## 6. Data sources (all public/legal — confirm before substituting)

- **Prices:** `yfinance` (NSE tickers with `.NS` suffix)
- **News:** NewsAPI (free tier) or GDELT — no scraping of sites that disallow it
- **Filings/circulars:** SEBI's public circular PDFs (seed set pre-downloaded into `data/raw/sebi_circulars/`), public annual reports
- **Sentiment training data:** a public labeled dataset (e.g. Financial PhraseBank) — do not fabricate labels

---

## 7. Environment

- Python 3.10+
- Key libraries: `numpy`, `pandas`, `matplotlib`, `torch`, `transformers`, `spacy`, `scikit-learn`, `langchain`, `crewai`, `faiss-cpu` (or `chromadb`), `streamlit` (or `gradio`), `yfinance`, `python-dotenv`
- API keys required (stored in `.env`, never committed): Hugging Face token, NewsAPI key, LLM provider key for CrewAI agents
- Pin versions in `requirements.txt` as they're added — don't leave it unpinned

---

## 8. What "good" looks like at the end

A recruiter should be able to:
1. Read the README and understand the architecture in under a minute (diagram + one paragraph per agent)
2. Run the dashboard locally and ask a real question
3. See the agent reasoning trace and understand *why* the system answered the way it did
4. Open any notebook and see the optimizer/decoding-strategy comparisons as evidence of genuine experimentation, not just API plumbing

If a phase is running short on time, prioritize: working dashboard > agent orchestration > RAG grounding > fine-tuning > from-scratch NN > decoding/optimizer writeups. The dashboard and agents are what get demoed live; the rest are what get discussed in the interview.
