"""
From-scratch next-day price direction classifier — NumPy only, no autograd.

Pipeline:
    1. Load raw per-ticker OHLCV CSVs from data/raw/prices/
    2. Engineer lagged-return / rolling-stat features per ticker (no leakage
       across the t-1 boundary, and no leakage across tickers)
    3. Pool all 8 tickers into one dataset (no ticker-identity feature — the
       point is to test whether direction-prediction generalizes across
       stocks, not to let the model memorize per-stock bias)
    4. Cache the pooled, labeled table to data/processed/prices/pooled_features.csv
       so forecaster_rnn.py can train/validate on the exact same rows and
       target, rather than re-deriving features and risking drift between
       the two models
    5. Chronological 80/20 train/val split by date (2025-07-01 cutoff)
    6. Standardize features using train-set statistics only
    7. Train a from-scratch MLP (Dense(16,ReLU) -> Dense(8,ReLU) -> Dense(1,Sigmoid))
       with manually implemented forward pass, backprop, and gradient descent
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw" / "prices"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed" / "prices"
POOLED_PATH = PROCESSED_DIR / "pooled_features.csv"

TICKERS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "SUNPHARMA.NS",
    "MARUTI.NS",
    "PIIND.NS",
    "TATAPOWER.NS",
]

SPLIT_DATE = "2025-07-01"  # train: < SPLIT_DATE, val: >= SPLIT_DATE

FEATURE_COLUMNS = [
    "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag5", "ret_lag10",
    "roll_mean5", "roll_mean10", "roll_mean20",
    "roll_std5", "roll_std10",
]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def engineer_features(ticker: str) -> pd.DataFrame:
    """
    Build the labeled feature table for a single ticker.

    Operates entirely on that ticker's own chronological row sequence, so a
    missing trading day (e.g. PIIND.NS is missing 2026-06-26, a genuine
    trading halt) is simply absent from the sequence -- shift(1)/rolling()
    on the next available row pull from the last *available* row, not the
    previous calendar day. This means the return spanning a halt is the
    real multi-day move, never a fabricated zero-return day.
    """
    df = pd.read_csv(RAW_DIR / f"{ticker}.csv", index_col=0, parse_dates=True)
    df = df.sort_index()

    ret = df["Close"].pct_change(fill_method=None)  # r_t = (close_t - close_{t-1}) / close_{t-1}

    feats = pd.DataFrame(index=df.index)
    feats["ret_lag1"] = ret.shift(1)
    feats["ret_lag2"] = ret.shift(2)
    feats["ret_lag3"] = ret.shift(3)
    feats["ret_lag5"] = ret.shift(5)
    feats["ret_lag10"] = ret.shift(10)
    feats["roll_mean5"] = ret.shift(1).rolling(5).mean()
    feats["roll_mean10"] = ret.shift(1).rolling(10).mean()
    feats["roll_mean20"] = ret.shift(1).rolling(20).mean()
    feats["roll_std5"] = ret.shift(1).rolling(5).std()
    feats["roll_std10"] = ret.shift(1).rolling(10).std()

    feats["target"] = (ret > 0).astype(int)  # y_t: did price go up on day t
    feats["Ticker"] = ticker

    # Drop rolling-window warm-up rows (NaN features) and the first row
    # (NaN target undefined for t=0, NaN ret). Never fill these with 0.
    feats = feats.dropna()
    return feats


def build_pooled_dataset() -> pd.DataFrame:
    parts = [engineer_features(t) for t in TICKERS]
    pooled = pd.concat(parts, axis=0)
    pooled.index.name = "Date"
    pooled = pooled.sort_index()
    return pooled


# ---------------------------------------------------------------------------
# From-scratch MLP
# ---------------------------------------------------------------------------

class FromScratchMLP:
    """
    Dense(n_features, 16) -> ReLU -> Dense(16, 8) -> ReLU -> Dense(8, 1) -> Sigmoid

    Forward pass, backward pass, and parameter updates are all implemented
    manually with NumPy -- no autograd, no PyTorch/TensorFlow.
    """

    def __init__(self, n_features: int, seed: int = 42):
        rng = np.random.default_rng(seed)

        # He init for ReLU layers: N(0, sqrt(2 / fan_in))
        self.W1 = rng.standard_normal((n_features, 16)) * np.sqrt(2.0 / n_features)
        self.b1 = np.zeros((1, 16))
        self.W2 = rng.standard_normal((16, 8)) * np.sqrt(2.0 / 16)
        self.b2 = np.zeros((1, 8))

        # Glorot/Xavier init for the sigmoid output layer: N(0, sqrt(1 / fan_in))
        self.W3 = rng.standard_normal((8, 1)) * np.sqrt(1.0 / 8)
        self.b3 = np.zeros((1, 1))

        # Cached activations, populated by forward(), consumed by backward()
        self._cache = {}

    @staticmethod
    def _sigmoid(z):
        return 1.0 / (1.0 + np.exp(-z))

    def forward(self, X: np.ndarray) -> np.ndarray:
        Z1 = X @ self.W1 + self.b1
        A1 = np.maximum(0, Z1)          # ReLU
        Z2 = A1 @ self.W2 + self.b2
        A2 = np.maximum(0, Z2)          # ReLU
        Z3 = A2 @ self.W3 + self.b3
        A3 = self._sigmoid(Z3)          # y_hat

        self._cache = dict(X=X, Z1=Z1, A1=A1, Z2=Z2, A2=A2, Z3=Z3, A3=A3)
        return A3

    @staticmethod
    def bce_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
        eps = 1e-12  # avoid log(0)
        y_hat = np.clip(y_hat, eps, 1 - eps)
        n = y.shape[0]
        return float(-(1.0 / n) * np.sum(y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)))

    def backward(self, y: np.ndarray, lr: float) -> None:
        """Manual backprop: chain rule applied layer by layer, then a plain
        gradient descent update. y must be shape (N, 1)."""
        c = self._cache
        n = y.shape[0]
        y_hat = np.clip(c["A3"], 1e-12, 1 - 1e-12)

        # --- Output layer (BCE + sigmoid) ---
        dL_dA3 = -(1.0 / n) * (y / y_hat - (1 - y) / (1 - y_hat))   # dL/dy_hat
        dA3_dZ3 = y_hat * (1 - y_hat)                                # sigmoid'(Z3)
        dL_dZ3 = dL_dA3 * dA3_dZ3
        # Note: dL_dA3 * dA3_dZ3 algebraically reduces to (1/n)*(y_hat - y);
        # left unsimplified above so each chain-rule factor is visible.

        dL_dW3 = c["A2"].T @ dL_dZ3
        dL_db3 = np.sum(dL_dZ3, axis=0, keepdims=True)
        dL_dA2 = dL_dZ3 @ self.W3.T

        # --- Hidden layer 2 (ReLU) ---
        dA2_dZ2 = (c["Z2"] > 0).astype(float)   # ReLU derivative: 1 where Z2>0, else 0
        dL_dZ2 = dL_dA2 * dA2_dZ2

        dL_dW2 = c["A1"].T @ dL_dZ2
        dL_db2 = np.sum(dL_dZ2, axis=0, keepdims=True)
        dL_dA1 = dL_dZ2 @ self.W2.T

        # --- Hidden layer 1 (ReLU) ---
        dA1_dZ1 = (c["Z1"] > 0).astype(float)
        dL_dZ1 = dL_dA1 * dA1_dZ1

        dL_dW1 = c["X"].T @ dL_dZ1
        dL_db1 = np.sum(dL_dZ1, axis=0, keepdims=True)

        # --- Gradient descent update (plain SGD on full-batch gradients) ---
        self.W3 -= lr * dL_dW3
        self.b3 -= lr * dL_db3
        self.W2 -= lr * dL_dW2
        self.b2 -= lr * dL_db2
        self.W1 -= lr * dL_dW1
        self.b1 -= lr * dL_db1

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X) >= 0.5).astype(int)


def accuracy(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    return float(np.mean(y_pred.reshape(-1) == y_true.reshape(-1)))


# ---------------------------------------------------------------------------
# Naive baselines
# ---------------------------------------------------------------------------

def majority_class_baseline_accuracy(y_train: np.ndarray, y_val: np.ndarray) -> float:
    """Predict whichever class is more frequent in TRAIN, evaluate on val.

    Deliberately not "predict val's own majority class" -- that would use
    validation labels to construct the baseline, which is itself a form of
    leakage. The fair baseline is whatever a model could have committed to
    using only training-time information.
    """
    majority = 1.0 if y_train.mean() >= 0.5 else 0.0
    preds = np.full_like(y_val, majority)
    return accuracy(preds, y_val)


def persistence_baseline_accuracy(val_df: pd.DataFrame) -> tuple[float, int]:
    """Predict today's direction = the previous *available* trading day's
    actual direction (prev_target column, computed per-ticker via groupby
    shift so it respects each ticker's own gaps -- see PIIND.NS note)."""
    valid = val_df.dropna(subset=["prev_target"])
    dropped = len(val_df) - len(valid)
    preds = valid["prev_target"].to_numpy().reshape(-1, 1)
    actual = valid["target"].to_numpy().reshape(-1, 1).astype(float)
    return accuracy(preds, actual), dropped


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def main(epochs: int = 300, lr: float = 0.05, print_every: int = 25) -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pooled = build_pooled_dataset()

    # prev_target: each ticker's own previous *available* trading day's actual
    # direction. Computed via groupby shift so it walks each ticker's own row
    # sequence (post-dropna) rather than the calendar -- used for the
    # persistence baseline below, and cached in pooled_features.csv so
    # forecaster_rnn.py can report the identical baseline without recomputing it.
    pooled["prev_target"] = pooled.groupby("Ticker")["target"].shift(1)

    # Sanity check on the PIIND gap: confirm the row count dropped by the
    # halt day survives feature engineering (i.e. nothing re-inserted it),
    # and that no NaN/zero was silently created at that boundary.
    piind = pooled[pooled["Ticker"] == "PIIND.NS"]
    assert pd.Timestamp("2026-06-26") not in piind.index, "PIIND halt day leaked into features"
    assert piind[FEATURE_COLUMNS].isna().sum().sum() == 0, "Unexpected NaNs in PIIND features"
    print(f"[forecaster_nn] PIIND.NS check OK: {len(piind)} feature rows, "
          f"2026-06-26 absent, no NaNs introduced at the gap boundary.")

    piind_after_gap = piind[piind.index > "2026-06-26"].iloc[[0]]
    print(f"[forecaster_nn] PIIND.NS row immediately after the gap "
          f"({piind_after_gap.index[0].date()}): prev_target="
          f"{piind_after_gap['prev_target'].iloc[0]:.0f} sourced from the last "
          f"available trading day (2026-06-25), not zero-filled or calendar-interpolated.")

    pooled.to_csv(POOLED_PATH)
    print(f"[forecaster_nn] Saved pooled feature table ({len(pooled)} rows, "
          f"{pooled['Ticker'].nunique()} tickers) -> {POOLED_PATH}")

    train_df = pooled[pooled.index < SPLIT_DATE]
    val_df = pooled[pooled.index >= SPLIT_DATE]
    print(f"[forecaster_nn] Split at {SPLIT_DATE}: train={len(train_df)} rows, "
          f"val={len(val_df)} rows")

    X_train_raw = train_df[FEATURE_COLUMNS].to_numpy()
    y_train = train_df["target"].to_numpy().reshape(-1, 1).astype(float)
    X_val_raw = val_df[FEATURE_COLUMNS].to_numpy()
    y_val = val_df["target"].to_numpy().reshape(-1, 1).astype(float)

    scaler = StandardScaler().fit(X_train_raw)  # fit on train only
    X_train = scaler.transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)

    print(f"[forecaster_nn] Train target balance: "
          f"{y_train.mean():.3f} up / {1 - y_train.mean():.3f} down")
    print(f"[forecaster_nn] Val target balance:   "
          f"{y_val.mean():.3f} up / {1 - y_val.mean():.3f} down")
    print(f"[forecaster_nn] NOTE -- regime shift: train ({y_train.mean():.1%} up-days) and "
          f"val ({y_val.mean():.1%} up-days) come from different market regimes "
          f"(train: 2021-07 to 2025-06; val: 2025-07 to 2026-06, which skewed net-down "
          f"across the pooled basket). This is a real distribution shift between the "
          f"two windows, not a data artifact -- it's why a baseline derived from train's "
          f"class balance can land below val's own (look-ahead, not a fair baseline) "
          f"class balance.")

    maj_baseline_acc = majority_class_baseline_accuracy(y_train, y_val)
    pers_baseline_acc, pers_dropped = persistence_baseline_accuracy(val_df)
    print(f"[forecaster_nn] Majority-class baseline (train-derived, eval on val): "
          f"{maj_baseline_acc:.4f}")
    print(f"[forecaster_nn] Persistence baseline (yesterday's actual direction):  "
          f"{pers_baseline_acc:.4f}  ({pers_dropped} val rows dropped -- no prior trading day)")

    model = FromScratchMLP(n_features=X_train.shape[1])

    for epoch in range(1, epochs + 1):
        y_hat_train = model.forward(X_train)
        loss = model.bce_loss(y_hat_train, y_train)
        model.backward(y_train, lr=lr)

        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            val_loss = model.bce_loss(model.forward(X_val), y_val)
            train_acc = accuracy(model.predict(X_train), y_train)
            val_acc = accuracy(model.predict(X_val), y_val)
            print(f"[forecaster_nn] epoch {epoch:4d}/{epochs}  "
                  f"train_loss={loss:.4f}  val_loss={val_loss:.4f}  "
                  f"train_acc={train_acc:.4f}  val_acc={val_acc:.4f}")

    final_train_acc = accuracy(model.predict(X_train), y_train)
    final_val_acc = accuracy(model.predict(X_val), y_val)

    print(f"\n[forecaster_nn] ===== Validation set: model vs. naive baselines =====")
    print(f"  Majority-class baseline (train-derived) : {maj_baseline_acc:.4f}")
    print(f"  Persistence baseline (yesterday's dir.)  : {pers_baseline_acc:.4f}")
    print(f"  From-scratch NN                          : {final_val_acc:.4f}")
    print(f"\n[forecaster_nn] Final train accuracy: {final_train_acc:.4f}")
    print(f"[forecaster_nn] Final val accuracy:   {final_val_acc:.4f}")


if __name__ == "__main__":
    main()
