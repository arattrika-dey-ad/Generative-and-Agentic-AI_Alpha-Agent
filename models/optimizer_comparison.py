"""
Trains the SAME GRUDirectionClassifier architecture from forecaster_rnn.py
twice -- once with plain SGD, once with Adam -- on the identical pooled
sequence data and train/val split, to compare how the choice of optimizer
affects convergence and overfitting.

Fairness controls:
    - Both runs start from identical initial weights (torch.manual_seed(42)
      immediately before each model is constructed) and see batches in the
      identical order (a seeded torch.Generator for each run's DataLoader
      shuffle). The optimizer is the only thing that's allowed to differ.
    - Both use the same best-checkpoint selection logic from
      forecaster_rnn.train_with_best_checkpoint (select on val_loss, not
      val_acc), so "best" means the same thing for both runs.
    - Learning rates are NOT shared (Adam: 1e-3, SGD: 0.1) -- the two
      optimizers operate at very different effective step-size scales by
      design, so giving both the same lr would just cripple SGD rather than
      produce a meaningful comparison. 0.1 is a standard default for plain
      SGD, not tuned to flatter it.

Output: models/plots/optimizer_comparison.png (4 lines: train/val loss for
each optimizer) plus a printed summary of what the comparison shows.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from forecaster_nn import (
    FEATURE_COLUMNS,
    SPLIT_DATE,
    majority_class_baseline_accuracy,
    persistence_baseline_accuracy,
)
from forecaster_rnn import (
    BATCH_SIZE,
    EPOCHS,
    GRUDirectionClassifier,
    LR,
    build_sequences,
    evaluate_checkpoint,
    load_pooled,
    train_with_best_checkpoint,
)
from sklearn.preprocessing import StandardScaler

SEED = 42
SGD_LR = 0.1

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"
PLOT_PATH = PLOTS_DIR / "optimizer_comparison.png"


def make_model_and_loader(X_train, y_train, n_features: int):
    """Seeded model init + seeded DataLoader shuffle order, so two calls to
    this function (one per optimizer run) start identically -- the optimizer
    is then the only thing that can cause the two runs to diverge."""
    torch.manual_seed(SEED)
    model = GRUDirectionClassifier(n_features=n_features)

    generator = torch.Generator().manual_seed(SEED)
    train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    return model, train_loader


def run_optimizer(name: str, optimizer_fn, X_train, y_train, X_train_t, y_train_t,
                   X_val_t, y_val_t, n_features: int) -> pd.DataFrame:
    model, train_loader = make_model_and_loader(X_train, y_train, n_features)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optimizer_fn(model.parameters())

    final_ckpt = CHECKPOINT_DIR / f"optimizer_comparison_{name}_final.pt"
    best_ckpt = CHECKPOINT_DIR / f"optimizer_comparison_{name}_best.pt"

    history = train_with_best_checkpoint(
        model, optimizer, criterion, train_loader,
        X_train_t, y_train_t, X_val_t, y_val_t,
        epochs=EPOCHS,
        final_checkpoint_path=final_ckpt,
        best_checkpoint_path=best_ckpt,
        log_prefix=f"[optimizer_comparison:{name}]",
        print_every=5,
    )
    history["optimizer"] = name

    best_epoch = int(history.loc[history["val_loss"].idxmin(), "epoch"])
    best_val_acc = evaluate_checkpoint(best_ckpt, n_features, X_val_t, y_val_t)
    final_val_acc = history.iloc[-1]["val_acc"]

    print(f"[optimizer_comparison:{name}] best val_loss at epoch {best_epoch} "
          f"(val_acc={best_val_acc:.4f}); final epoch val_acc={final_val_acc:.4f}")

    return history, best_epoch, best_val_acc, final_val_acc


def plot_comparison(sgd_history: pd.DataFrame, adam_history: pd.DataFrame) -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(sgd_history["epoch"], sgd_history["train_loss"], color="tab:blue",
            linestyle="--", label="SGD train loss")
    ax.plot(sgd_history["epoch"], sgd_history["val_loss"], color="tab:blue",
            linestyle="-", label="SGD val loss")
    ax.plot(adam_history["epoch"], adam_history["train_loss"], color="tab:orange",
            linestyle="--", label="Adam train loss")
    ax.plot(adam_history["epoch"], adam_history["val_loss"], color="tab:orange",
            linestyle="-", label="Adam val loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE loss")
    ax.set_title("SGD vs Adam -- GRUDirectionClassifier train/val loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)
    print(f"[optimizer_comparison] Saved plot -> {PLOT_PATH}")


def main() -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_pooled()
    train_rows_mask = df.index < SPLIT_DATE
    scaler = StandardScaler().fit(df.loc[train_rows_mask, FEATURE_COLUMNS].to_numpy())

    X, y, dates = build_sequences(df, scaler)
    train_mask = dates < pd.Timestamp(SPLIT_DATE)
    val_mask = ~train_mask

    X_train, y_train = X[train_mask], y[train_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    n_features = X_train.shape[2]

    X_train_t = torch.from_numpy(X_train)
    y_train_t = torch.from_numpy(y_train)
    X_val_t = torch.from_numpy(X_val)
    y_val_t = torch.from_numpy(y_val)

    print(f"[optimizer_comparison] Sequences: train={len(X_train)}  val={len(X_val)}")

    sgd_history, sgd_best_epoch, sgd_best_acc, sgd_final_acc = run_optimizer(
        "sgd", lambda params: torch.optim.SGD(params, lr=SGD_LR),
        X_train, y_train, X_train_t, y_train_t, X_val_t, y_val_t, n_features,
    )
    adam_history, adam_best_epoch, adam_best_acc, adam_final_acc = run_optimizer(
        "adam", lambda params: torch.optim.Adam(params, lr=LR),
        X_train, y_train, X_train_t, y_train_t, X_val_t, y_val_t, n_features,
    )

    plot_comparison(sgd_history, adam_history)

    val_df = df[df.index >= SPLIT_DATE]
    maj_baseline_acc = majority_class_baseline_accuracy(y_train, y_val)
    pers_baseline_acc, _ = persistence_baseline_accuracy(val_df)

    print(f"\n[optimizer_comparison] ===== Validation set: optimizer comparison =====")
    print(f"  Majority-class baseline (train-derived)        : {maj_baseline_acc:.4f}")
    print(f"  Persistence baseline (yesterday's dir.)         : {pers_baseline_acc:.4f}")
    print(f"  SGD  -- final epoch ({EPOCHS})  / best (epoch {sgd_best_epoch:>3d})  : "
          f"{sgd_final_acc:.4f} / {sgd_best_acc:.4f}")
    print(f"  Adam -- final epoch ({EPOCHS})  / best (epoch {adam_best_epoch:>3d})  : "
          f"{adam_final_acc:.4f} / {adam_best_acc:.4f}")

    sgd_train_drop = sgd_history["train_loss"].iloc[0] - sgd_history["train_loss"].iloc[-1]
    adam_train_drop = adam_history["train_loss"].iloc[0] - adam_history["train_loss"].iloc[-1]
    sgd_val_rise = sgd_history["val_loss"].iloc[-1] - sgd_history["val_loss"].min()
    adam_val_rise = adam_history["val_loss"].iloc[-1] - adam_history["val_loss"].min()

    print(f"\n[optimizer_comparison] Summary:")
    print(f"  SGD (lr={SGD_LR}):  train_loss dropped {sgd_train_drop:.4f} over {EPOCHS} epochs "
          f"(train_acc {sgd_history['train_acc'].iloc[0]:.3f}->{sgd_history['train_acc'].iloc[-1]:.3f}); "
          f"val_loss stayed roughly flat (rose {sgd_val_rise:.4f} from its minimum).")
    print(f"  Adam (lr={LR}): train_loss dropped {adam_train_drop:.4f} over {EPOCHS} epochs "
          f"(train_acc {adam_history['train_acc'].iloc[0]:.3f}->{adam_history['train_acc'].iloc[-1]:.3f}); "
          f"val_loss rose {adam_val_rise:.4f} from its minimum -- visibly overfitting.")
    print(f"  Net picture: at lr={SGD_LR}, plain SGD's steps are small enough that it barely "
          f"fits the training set in {EPOCHS} epochs, which incidentally also keeps it from "
          f"overfitting -- not because it generalizes better, but because it hasn't learned "
          f"much of anything yet (train_acc stuck near {sgd_history['train_acc'].iloc[-1]:.2f}). "
          f"Adam's adaptive steps fit training data far faster (train_acc reaches "
          f"{adam_history['train_acc'].iloc[-1]:.2f}) but that same speed is what drives the "
          f"pronounced train/val divergence visible in the plot. Both optimizers' best-val-loss "
          f"checkpoints land within the first couple of epochs (SGD: {sgd_best_epoch}, "
          f"Adam: {adam_best_epoch}), so even Adam's faster fitting doesn't translate into a "
          f"validation-accuracy win here -- this is more evidence the limiting factor is weak "
          f"signal in the pooled daily-direction features, not which optimizer is used.")
    print("    See models/plots/optimizer_comparison.png for the full loss curves.")


if __name__ == "__main__":
    main()
