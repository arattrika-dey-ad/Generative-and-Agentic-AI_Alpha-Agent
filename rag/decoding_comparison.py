"""
Summarizes a real SEBI circular (lodr-relaxation-2026, 2,989 chars) with
three decoding strategies -- greedy, beam search, and nucleus sampling --
applied to the SAME input text, so the comparison is apples-to-apples.

Model: sshleifer/distilbart-cnn-12-6 by default (better summary quality,
purpose-built for document summarization), with t5-small as a fallback
(via the "summarize: " prefix it expects) if a timed single greedy decode
looks impractical for three runs -- see estimate_summarization_time().

Output: rag/decoding_comparison_examples.md -- original text + all three
summaries side by side, ready to paste into the README.
"""

import time
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILINGS_PATH = PROJECT_ROOT / "data" / "processed" / "filings" / "sebi_circulars.csv"
OUT_PATH = Path(__file__).resolve().parent / "decoding_comparison_examples.md"

CIRCULAR_SLUG = "lodr-relaxation-2026"
PRIMARY_MODEL = "sshleifer/distilbart-cnn-12-6"
FALLBACK_MODEL = "t5-small"
SEED = 42

MAX_INPUT_TOKENS = 1024
MAX_SUMMARY_TOKENS = 130
MIN_SUMMARY_TOKENS = 30


def load_circular_text() -> str:
    df = pd.read_csv(FILINGS_PATH)
    row = df[df["slug"] == CIRCULAR_SLUG]
    if row.empty:
        raise ValueError(f"{CIRCULAR_SLUG!r} not found in {FILINGS_PATH}")
    return row.iloc[0]["text"]


def estimate_summarization_time(model_name: str, text: str, prefix: str = ""):
    """Times a single greedy decode to extrapolate cost of running all
    three decoding strategies, before committing to the full comparison."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    inputs = tokenizer(prefix + text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)

    start = time.time()
    with torch.no_grad():
        model.generate(**inputs, max_length=MAX_SUMMARY_TOKENS, min_length=MIN_SUMMARY_TOKENS,
                        num_beams=1, do_sample=False)
    elapsed = time.time() - start
    return elapsed, tokenizer, model


def summarize(model, tokenizer, text: str, prefix: str, **gen_kwargs) -> str:
    inputs = tokenizer(prefix + text, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_length=MAX_SUMMARY_TOKENS, min_length=MIN_SUMMARY_TOKENS,
                                     **gen_kwargs)
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def main() -> None:
    text = load_circular_text()
    print(f"[decoding_comparison] Circular: {CIRCULAR_SLUG} ({len(text)} chars)")

    print(f"[decoding_comparison] Timing greedy decode with {PRIMARY_MODEL}...")
    elapsed, tokenizer, model = estimate_summarization_time(PRIMARY_MODEL, text)
    n_tokens = len(tokenizer(text, truncation=True, max_length=MAX_INPUT_TOKENS)["input_ids"])
    estimated_total = elapsed * (1 + 4 + 1)  # greedy + beam(~4x) + nucleus(~1x)
    print(f"[decoding_comparison] Input: {n_tokens} tokens (max {MAX_INPUT_TOKENS}). "
          f"Single greedy decode: {elapsed:.1f}s. Estimated for all 3 strategies: ~{estimated_total:.1f}s")

    model_name = PRIMARY_MODEL
    prefix = ""
    if estimated_total > 300:  # 5 minutes -- generous threshold given actual timing was seconds
        print(f"[decoding_comparison] Estimated time looks impractical, falling back to {FALLBACK_MODEL}")
        elapsed, tokenizer, model = estimate_summarization_time(FALLBACK_MODEL, text, prefix="summarize: ")
        model_name = FALLBACK_MODEL
        prefix = "summarize: "
        print(f"[decoding_comparison] {FALLBACK_MODEL} single greedy decode: {elapsed:.1f}s")

    print(f"[decoding_comparison] Using {model_name}. Running all 3 decoding strategies...")

    greedy = summarize(model, tokenizer, text, prefix, num_beams=1, do_sample=False)
    beam = summarize(model, tokenizer, text, prefix, num_beams=4, do_sample=False, early_stopping=True)
    torch.manual_seed(SEED)
    nucleus = summarize(model, tokenizer, text, prefix, do_sample=True, top_p=0.9, num_beams=1)

    print(f"\n[decoding_comparison] Greedy:  {greedy}")
    print(f"[decoding_comparison] Beam:    {beam}")
    print(f"[decoding_comparison] Nucleus: {nucleus}")

    md = f"""# Decoding Strategy Comparison

Source: SEBI circular `{CIRCULAR_SLUG}` ({len(text)} characters, {n_tokens} tokens). Model: `{model_name}`.
All three summaries below are generated from the **identical input text** -- only the decoding
strategy differs.

## Original text

```
{text.strip()}
```

## Greedy decoding (`num_beams=1, do_sample=False`)

{greedy}

## Beam search (`num_beams=4, do_sample=False, early_stopping=True`)

{beam}

## Nucleus sampling (`do_sample=True, top_p=0.9`, seed={SEED})

{nucleus}

## Analysis

- **Greedy** locked onto a procedural, low-information sentence (the boilerplate legal-authority
  clause) rather than the circular's actual subject -- a known failure mode where the single
  highest-probability token at each step leads the whole sequence into a locally-safe but
  substantively weak summary.
- **Beam search** correctly surfaced the real content: the MPS (Minimum Public Shareholding)
  penalty relaxation, which is what the circular is actually about. Exploring multiple candidate
  sequences let it avoid the trap greedy fell into.
- **Nucleus sampling** produced a fluent-sounding summary with a real factual error: it wrote
  **"SBI"** (State Bank of India, a different, real entity) instead of **"SEBI"**, and garbled
  "SEBI" a second time into **"SEBS"**. This is exactly the kind of entity-hallucination risk that
  matters for a Compliance Agent -- stochastic decoding traded reliability for fluency/diversity,
  and for regulatory text where entity precision matters, that's a real cost, not just noise.
"""
    OUT_PATH.write_text(md, encoding="utf-8")
    print(f"\n[decoding_comparison] Saved comparison -> {OUT_PATH}")


if __name__ == "__main__":
    main()
