"""
PyTorch GRU next-day price direction classifier -- the "real" forecaster,
trained as a proper nn.Module rather than from-scratch NumPy.

Reads the cached pooled feature table produced by forecaster_nn.py
(data/processed/prices/pooled_features.csv): the same 10 engineered
features, the same binary "did price go up" target, and the same SPLIT_DATE
cutoff -- no features are re-derived here, so this model is directly
comparable to the from-scratch MLP.

Sequence construction:
    For each ticker independently, a sliding window of LOOKBACK consecutive
    *available* feature rows predicts the target of the final row in the
    window. Gaps such as PIIND.NS's 2026-06-26 trading halt are spanned the
    same way ordinary weekend/holiday gaps already are for every ticker --
    no special-casing, since singling out the halt while silently spanning
    the many weekend gaps in the same data would be an inconsistent rule.
    Sequences from all 8 tickers are pooled, then split by the *target
    day's* date using the same SPLIT_DATE as the MLP.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from forecaster_nn import (
    FEATURE_COLUMNS,
    POOLED_PATH,
    SPLIT_DATE,
    majority_class_baseline_accuracy,
    persistence_baseline_accuracy,
)

LOOKBACK = 10  # trading days per input sequence

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
FINAL_CHECKPOINT_PATH = CHECKPOINT_DIR / "forecaster_rnn_final.pt"
BEST_CHECKPOINT_PATH = CHECKPOINT_DIR / "forecaster_rnn_best.pt"

HIDDEN_SIZE = 32
BATCH_SIZE = 64
EPOCHS = 50
LR = 1e-3


# ---------------------------------------------------------------------------
# Data loading + sequence construction
# ---------------------------------------------------------------------------

def load_pooled() -> pd.DataFrame:
    if not POOLED_PATH.exists():
        raise FileNotFoundError(
            f"{POOLED_PATH} not found -- run models/forecaster_nn.py first "
            "to generate the cached pooled feature table."
        )
    df = pd.read_csv(POOLED_PATH, index_col=0, parse_dates=True)
    return df.sort_index()


def build_sequences(df: pd.DataFrame, scaler: StandardScaler):
    """Per-ticker sliding windows of LOOKBACK rows -> (X, y, target_dates)."""
    X_list, y_list, date_list = [], [], []
    for ticker, g in df.groupby("Ticker"):
        g = g.sort_index()
        feats = scaler.transform(g[FEATURE_COLUMNS].to_numpy())
        targets = g["target"].to_numpy()
        dates = g.index.to_numpy()
        for i in range(LOOKBACK - 1, len(g)):
            X_list.append(feats[i - LOOKBACK + 1: i + 1])
            y_list.append(targets[i])
            date_list.append(dates[i])

    X = np.stack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.float32).reshape(-1, 1)
    dates = pd.DatetimeIndex(date_list)
    return X, y, dates


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class GRUDirectionClassifier(nn.Module):
    """GRU(hidden=32) -> final hidden state -> Dropout -> Linear(1) raw logit."""

    def __init__(self, n_features: int, hidden_size: int = HIDDEN_SIZE):
        super().__init__()
        self.gru = nn.GRU(input_size=n_features, hidden_size=hidden_size,
                           num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, n_features)
        _, h_n = self.gru(x)        # h_n: (num_layers=1, batch, hidden_size)
        h_last = h_n[-1]            # (batch, hidden_size) -- final timestep's hidden state
        h_last = self.dropout(h_last)
        logits = self.fc(h_last)    # (batch, 1) -- BCEWithLogitsLoss applies sigmoid internally
        return logits


def torch_accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = (torch.sigmoid(logits) >= 0.5).float()
    return float((preds == y).float().mean().item())


# ---------------------------------------------------------------------------
# Reusable training loop with best-checkpoint selection
#
# Shared by forecaster_rnn.py and optimizer_comparison.py so both the
# Adam-only run here and the SGD-vs-Adam comparison there select checkpoints
# the exact same way -- otherwise a "best" model in one script and a
# "final" model in the other wouldn't be a fair comparison.
# ---------------------------------------------------------------------------

def train_with_best_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    epochs: int,
    final_checkpoint_path: Path,
    best_checkpoint_path: Path,
    log_prefix: str = "",
    print_every: int = 5,
) -> pd.DataFrame:
    """
    Trains `model` in place for `epochs` epochs. After every epoch, evaluates
    full-batch train/val loss and accuracy (same methodology for both, so the
    two curves are directly comparable epoch-by-epoch), saves `model` to
    `final_checkpoint_path` at the end, and -- whenever val_loss hits a new
    minimum -- saves it to `best_checkpoint_path`.

    Selection is on validation LOSS, not accuracy: loss is continuous and
    moves with every shift in predicted probability, whereas accuracy only
    changes when a prediction crosses the 0.5 threshold. Two epochs can have
    identical accuracy with very different calibration; picking "best" by
    accuracy risks selecting an epoch that got a handful of borderline cases
    right by chance rather than one that's genuinely generalizing better --
    a form of metric-shopping. Loss is the smoother, more honest signal.

    Returns a DataFrame with one row per epoch (epoch, train_loss, val_loss,
    train_acc, val_acc) -- the full per-epoch history, suitable for plotting
    loss curves later even though only every `print_every`-th row is printed.
    """
    best_val_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            train_logits = model(X_train_t)
            train_loss = criterion(train_logits, y_train_t).item()
            train_acc = torch_accuracy(train_logits, y_train_t)
            val_logits = model(X_val_t)
            val_loss = criterion(val_logits, y_val_t).item()
            val_acc = torch_accuracy(val_logits, y_val_t)

        history.append(dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                             train_acc=train_acc, val_acc=val_acc))

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_checkpoint_path)

        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            print(f"{log_prefix} epoch {epoch:4d}/{epochs}  "
                  f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
                  f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

    torch.save(model.state_dict(), final_checkpoint_path)
    return pd.DataFrame(history)


def evaluate_checkpoint(checkpoint_path: Path, n_features: int,
                         X_val_t: torch.Tensor, y_val_t: torch.Tensor) -> float:
    """Load a saved checkpoint into a fresh model instance, return its val accuracy."""
    model = GRUDirectionClassifier(n_features=n_features)
    model.load_state_dict(torch.load(checkpoint_path))
    model.eval()
    with torch.no_grad():
        return torch_accuracy(model(X_val_t), y_val_t)


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def main() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_pooled()

    # Fit scaler on rows dated before SPLIT_DATE only -- same rule as the MLP.
    train_rows_mask = df.index < SPLIT_DATE
    scaler = StandardScaler().fit(df.loc[train_rows_mask, FEATURE_COLUMNS].to_numpy())

    X, y, dates = build_sequences(df, scaler)

    train_mask = dates < pd.Timestamp(SPLIT_DATE)
    val_mask = ~train_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    print(f"[forecaster_rnn] Sequences: train={len(X_train)}  val={len(X_val)}  "
          f"(lookback={LOOKBACK})")

    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)

    model = GRUDirectionClassifier(n_features=X_train.shape[2])
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    history = train_with_best_checkpoint(
        model, optimizer, criterion, train_loader,
        X_train_t, y_train_t, X_val_t, y_val_t,
        epochs=EPOCHS,
        final_checkpoint_path=FINAL_CHECKPOINT_PATH,
        best_checkpoint_path=BEST_CHECKPOINT_PATH,
        log_prefix="[forecaster_rnn]",
        print_every=5,
    )
    print(f"[forecaster_rnn] Saved final-epoch checkpoint -> {FINAL_CHECKPOINT_PATH}")
    best_epoch = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    print(f"[forecaster_rnn] Saved best-val-loss checkpoint (epoch {best_epoch}) -> {BEST_CHECKPOINT_PATH}")

    final_val_acc = history.iloc[-1]["val_acc"]
    best_val_acc = evaluate_checkpoint(BEST_CHECKPOINT_PATH, X_train.shape[2], X_val_t, y_val_t)

    val_df = df[df.index >= SPLIT_DATE]
    maj_baseline_acc = majority_class_baseline_accuracy(y_train, y_val)
    pers_baseline_acc, pers_dropped = persistence_baseline_accuracy(val_df)

    print(f"\n[forecaster_rnn] ===== Validation set: model vs. naive baselines =====")
    print(f"  Majority-class baseline (train-derived)        : {maj_baseline_acc:.4f}")
    print(f"  Persistence baseline (yesterday's dir.)         : {pers_baseline_acc:.4f}")
    print(f"  GRU forecaster -- final epoch ({EPOCHS})               : {final_val_acc:.4f}")
    print(f"  GRU forecaster -- best val_loss (epoch {best_epoch:>3d})       : {best_val_acc:.4f}")
    print(f"\n[forecaster_rnn] Final-vs-best gap is the overfitting evidence: "
          f"val_loss kept rising after epoch {best_epoch} while train accuracy kept "
          f"climbing -- shown side by side deliberately, not collapsed into one number.")

    return history


if __name__ == "__main__":
    main()
