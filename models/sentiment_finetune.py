"""
Fine-tunes distilbert-base-uncased for 3-class financial sentiment
(positive/negative/neutral) on the Financial PhraseBank dataset (see
NOTICE.md for attribution/license -- CC-BY-NC-SA-3.0, non-commercial use),
and compares it against a TF-IDF + LogisticRegression baseline.

Financial PhraseBank is downloaded directly from its source zip, bypassing
the `datasets` library (which dropped support for this repo's legacy
loading-script format) -- see download_financial_phrasebank().

Two comparisons, not one:
    1. Rigorous: TF-IDF+LR baseline fit fresh on PhraseBank's own
       vocabulary -- NOT Phase 2's fitted GDELT vectorizer, since GDELT
       headline vocabulary and PhraseBank's more formal sentence
       vocabulary differ enough that reusing the exact fitted object would
       bias against the baseline via vocabulary mismatch, not genuine
       methodological weakness -- vs. fine-tuned DistilBERT, both
       trained/evaluated on the identical PhraseBank train/val split.
    2. Applied: both trained models score the SAME real Phase 2 GDELT
       headlines (data/processed/news/cleaned_headlines.csv) -- no ground
       truth there, so no accuracy number, but a genuine agreement/
       disagreement comparison on the project's actual data.

Base model is deliberately generic (distilbert-base-uncased), not an
already-finance-tuned checkpoint like ProsusAI/finbert -- the point is to
prove genuine fine-tuning, not call an API-equivalent shortcut.
"""

import time
import zipfile
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_PHRASEBANK_DIR = PROJECT_ROOT / "data" / "raw" / "financial_phrasebank"
PROCESSED_SENTIMENT_DIR = PROJECT_ROOT / "data" / "processed" / "sentiment"
CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints" / "sentiment_finetune"
CLEANED_NEWS_PATH = PROJECT_ROOT / "data" / "processed" / "news" / "cleaned_headlines.csv"

PHRASEBANK_URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
PHRASEBANK_CONFIG = "66Agree"

# Same TF-IDF hyperparameters as nlp/embeddings_baseline.py -- same
# methodology, re-fit on a different corpus (see module docstring).
NGRAM_RANGE = (1, 2)
MAX_FEATURES = 3000
MIN_DF = 2

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

BASE_MODEL = "distilbert-base-uncased"
MAX_LENGTH = 96
BATCH_SIZE = 16
EPOCHS = 3
SEED = 42


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def download_financial_phrasebank() -> list[tuple[str, str]]:
    """Downloads and parses Financial PhraseBank directly from its source
    zip (see NOTICE.md). Returns a list of (sentence, label) tuples."""
    RAW_PHRASEBANK_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_PHRASEBANK_DIR / "FinancialPhraseBank-v1.0.zip"

    if not zip_path.exists():
        r = requests.get(PHRASEBANK_URL, timeout=60)
        r.raise_for_status()
        zip_path.write_bytes(r.content)

    with zipfile.ZipFile(zip_path) as z:
        with z.open(f"FinancialPhraseBank-v1.0/Sentences_{PHRASEBANK_CONFIG}.txt") as f:
            lines = f.read().decode("iso-8859-1").splitlines()

    examples = []
    for line in lines:
        if "@" not in line:
            continue
        sentence, label = line.rsplit("@", 1)
        examples.append((sentence.strip(), label.strip()))
    return examples


class PhraseBankDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.encodings = tokenizer(list(texts), truncation=True, padding=True, max_length=MAX_LENGTH)
        self.labels = [LABEL2ID[l] for l in labels]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


# ---------------------------------------------------------------------------
# TF-IDF + LogisticRegression baseline
# ---------------------------------------------------------------------------

def train_tfidf_baseline(train_texts, train_labels, val_texts, val_labels):
    vectorizer = TfidfVectorizer(ngram_range=NGRAM_RANGE, max_features=MAX_FEATURES, min_df=MIN_DF)
    X_train = vectorizer.fit_transform(train_texts)
    X_val = vectorizer.transform(val_texts)

    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(X_train, train_labels)

    val_preds = clf.predict(X_val)
    acc = accuracy_score(val_labels, val_preds)
    macro_f1 = f1_score(val_labels, val_preds, average="macro", labels=list(LABEL2ID.keys()))
    return vectorizer, clf, acc, macro_f1


# ---------------------------------------------------------------------------
# CPU timing estimate -- run BEFORE committing to the full fine-tuning run
# ---------------------------------------------------------------------------

def estimate_training_time(train_texts, train_labels, n_timing_steps: int = 5) -> dict:
    """Times a handful of manual forward+backward+optimizer steps on a
    throwaway model instance to extrapolate total fine-tuning wall-clock
    time, without committing to (or polluting) the real training run."""
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=3)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

    batch_texts = train_texts[:BATCH_SIZE]
    batch_labels = torch.tensor([LABEL2ID[l] for l in train_labels[:BATCH_SIZE]])
    enc = tokenizer(list(batch_texts), truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")

    steps_per_epoch = -(-len(train_texts) // BATCH_SIZE)  # ceil division
    total_steps = steps_per_epoch * EPOCHS

    start = time.time()
    for _ in range(n_timing_steps):
        optimizer.zero_grad()
        outputs = model(**enc, labels=batch_labels)
        outputs.loss.backward()
        optimizer.step()
    elapsed = time.time() - start

    per_step = elapsed / n_timing_steps
    estimated_seconds = per_step * total_steps

    return {
        "per_step_seconds": per_step,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "estimated_total_seconds": estimated_seconds,
    }


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def fine_tune_distilbert(train_texts, train_labels, val_texts, val_labels):
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
    )

    train_ds = PhraseBankDataset(train_texts, train_labels, tokenizer)
    val_ds = PhraseBankDataset(val_texts, val_labels, tokenizer)

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR / "trainer_tmp"),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=50,
        report_to=[],
        seed=SEED,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
    )
    trainer.train()
    eval_metrics = trainer.evaluate()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(CHECKPOINT_DIR)
    tokenizer.save_pretrained(CHECKPOINT_DIR)

    return model, tokenizer, eval_metrics


# ---------------------------------------------------------------------------
# Prediction helpers (shared by the qualitative comparison below)
# ---------------------------------------------------------------------------

def predict_tfidf(vectorizer, clf, texts: list[str]) -> list[str]:
    X = vectorizer.transform(texts)
    return list(clf.predict(X))


def predict_distilbert(model, tokenizer, texts: list[str], batch_size: int = 32) -> list[str]:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            enc = tokenizer(batch, truncation=True, padding=True, max_length=MAX_LENGTH, return_tensors="pt")
            logits = model(**enc).logits
            batch_preds = logits.argmax(dim=-1).tolist()
            preds.extend(ID2LABEL[p] for p in batch_preds)
    return preds


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def main() -> None:
    print("[sentiment_finetune] Downloading Financial PhraseBank...")
    examples = download_financial_phrasebank()
    texts = [t for t, l in examples]
    labels = [l for t, l in examples]
    print(f"[sentiment_finetune] Loaded {len(examples)} examples, label distribution: {Counter(labels)}")

    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=SEED, stratify=labels
    )
    print(f"[sentiment_finetune] Train={len(train_texts)}  Val={len(val_texts)}")

    print("\n[sentiment_finetune] Training TF-IDF + LogisticRegression baseline...")
    vectorizer, clf, tfidf_acc, tfidf_macro_f1 = train_tfidf_baseline(
        train_texts, train_labels, val_texts, val_labels
    )
    print(f"[sentiment_finetune] TF-IDF+LR baseline: accuracy={tfidf_acc:.4f}  macro_f1={tfidf_macro_f1:.4f}")

    PROCESSED_SENTIMENT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, PROCESSED_SENTIMENT_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(clf, PROCESSED_SENTIMENT_DIR / "tfidf_logreg.joblib")
    print(f"[sentiment_finetune] Saved TF-IDF baseline artifacts -> {PROCESSED_SENTIMENT_DIR}")

    print("\n[sentiment_finetune] Fine-tuning distilbert-base-uncased "
          f"({EPOCHS} epochs, ~38 min estimated on CPU)...")
    model, tokenizer, eval_metrics = fine_tune_distilbert(train_texts, train_labels, val_texts, val_labels)
    print(f"[sentiment_finetune] DistilBERT eval metrics: {eval_metrics}")
    print(f"[sentiment_finetune] Saved fine-tuned model -> {CHECKPOINT_DIR}")

    print(f"\n[sentiment_finetune] ===== PhraseBank validation set: baseline vs fine-tuned =====")
    print(f"  TF-IDF + LogisticRegression : accuracy={tfidf_acc:.4f}  macro_f1={tfidf_macro_f1:.4f}")
    print(f"  Fine-tuned DistilBERT       : accuracy={eval_metrics['eval_accuracy']:.4f}  "
          f"macro_f1={eval_metrics['eval_macro_f1']:.4f}")

    if not CLEANED_NEWS_PATH.exists():
        print(f"\n[sentiment_finetune] {CLEANED_NEWS_PATH} not found -- skipping qualitative comparison")
        return

    news_df = pd.read_csv(CLEANED_NEWS_PATH)

    print(f"\n[sentiment_finetune] Scoring all {len(news_df)} real Phase 2 GDELT headlines with both models...")
    all_tfidf_preds = predict_tfidf(vectorizer, clf, news_df["title"].tolist())
    all_distilbert_preds = predict_distilbert(model, tokenizer, news_df["title"].tolist())
    agreement_rate = float((pd.Series(all_tfidf_preds) == pd.Series(all_distilbert_preds)).mean())

    full_df = news_df[["ticker", "title"]].copy()
    full_df["tfidf_pred"] = all_tfidf_preds
    full_df["distilbert_pred"] = all_distilbert_preds
    full_df["agree"] = full_df["tfidf_pred"] == full_df["distilbert_pred"]
    out_path = PROCESSED_SENTIMENT_DIR / "qualitative_comparison.csv"
    full_df.to_csv(out_path, index=False)

    print(f"\n[sentiment_finetune] Qualitative comparison on real Phase 2 headlines:")
    print(f"  Overall agreement rate: {agreement_rate:.4f}")
    print(f"  Full comparison ({len(full_df)} rows) saved -> {out_path}")

    sample_df = full_df.sample(n=20, random_state=SEED)
    print(f"\n[sentiment_finetune] Sample of 20:")
    print(sample_df.to_string(index=False))


if __name__ == "__main__":
    main()
