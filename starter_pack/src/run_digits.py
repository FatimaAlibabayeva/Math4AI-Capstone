"""Digits benchmark: train both models, evaluate with repeated seeds, report
mean test metrics with 95% confidence intervals."""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import SoftmaxRegression, NeuralNetwork
from optimizers import SGDOptimizer, AdamOptimizer
from train import train_model, evaluate
from plotting import savefig
from config import DATA_DIR, RESULTS_DIR

EPOCHS = 200
BATCH_SIZE = 64
REG = 1e-4
HIDDEN_DIM = 32
NUM_CLASSES = 10
SEEDS = [0, 1, 2, 3, 4]
T_CRIT = 2.776  # t_{4, 0.025} for 95% CI with 5 samples


def load_digits():
    dig = np.load(os.path.join(DATA_DIR, "digits_data.npz"))
    sp = np.load(os.path.join(DATA_DIR, "digits_split_indices.npz"))
    X, y = dig["X"], dig["y"]
    return (
        X[sp["train_idx"]], y[sp["train_idx"]],
        X[sp["val_idx"]], y[sp["val_idx"]],
        X[sp["test_idx"]], y[sp["test_idx"]],
    )


def ci_95(values):
    """95% confidence interval: mean ± t_{n-1, 0.025} * s / sqrt(n)."""
    arr = np.array(values)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    margin = T_CRIT * std / np.sqrt(len(arr))
    return mean, margin


def train_single_run(X_tr, y_tr, X_val, y_val, model_type, seed, verbose=True):
    """Train one model from a given seed and return the checkpoint model + history."""
    d = X_tr.shape[1]
    if model_type == "softmax":
        model = SoftmaxRegression(d, NUM_CLASSES, seed=seed)
        opt = SGDOptimizer(lr=0.05)
    else:
        model = NeuralNetwork(d, HIDDEN_DIM, NUM_CLASSES, seed=seed)
        opt = AdamOptimizer(model.params, lr=0.001)

    history, best_epoch = train_model(
        model, opt, X_tr, y_tr, X_val, y_val, NUM_CLASSES,
        epochs=EPOCHS, batch_size=BATCH_SIZE, reg=REG, seed=seed,
        use_best_checkpoint=True, verbose=verbose,
    )
    return model, history, best_epoch


def repeated_seed_eval(X_tr, y_tr, X_val, y_val, X_te, y_te, model_type):
    """Run 5-seed evaluation and report mean ± CI."""
    test_accs, test_ces = [], []

    for seed in SEEDS:
        model, _, best_ep = train_single_run(
            X_tr, y_tr, X_val, y_val, model_type, seed, verbose=False
        )
        te_ce, _, te_acc = evaluate(model, X_te, y_te, NUM_CLASSES, REG)
        test_accs.append(te_acc)
        test_ces.append(te_ce)
        print(f"    seed={seed}  best_ep={best_ep:3d}  "
              f"test CE={te_ce:.4f}  test acc={te_acc:.4f}")

    acc_mean, acc_margin = ci_95(test_accs)
    ce_mean, ce_margin = ci_95(test_ces)
    return {
        "acc_mean": acc_mean, "acc_margin": acc_margin,
        "ce_mean": ce_mean, "ce_margin": ce_margin,
        "accs": test_accs, "ces": test_ces,
    }


def main():
    print("=" * 60)
    print("DIGITS BENCHMARK")
    print("=" * 60)
    X_tr, y_tr, X_val, y_val, X_te, y_te = load_digits()
    print(f"  Train: {len(y_tr)}  Val: {len(y_val)}  Test: {len(y_te)}")

    # --- Single representative run for training curves ---
    print("\n--- Softmax Regression (representative run, seed=42) ---")
    sm, sm_hist, sm_best = train_single_run(X_tr, y_tr, X_val, y_val, "softmax", 42)
    sm_ce, _, sm_acc = evaluate(sm, X_te, y_te, NUM_CLASSES, REG)
    print(f"  Best epoch: {sm_best}  Test CE: {sm_ce:.4f}  Test Acc: {sm_acc:.4f}")

    print("\n--- Neural Network (representative run, seed=42) ---")
    nn, nn_hist, nn_best = train_single_run(X_tr, y_tr, X_val, y_val, "nn", 42)
    nn_ce, _, nn_acc = evaluate(nn, X_te, y_te, NUM_CLASSES, REG)
    print(f"  Best epoch: {nn_best}  Test CE: {nn_ce:.4f}  Test Acc: {nn_acc:.4f}")

    # --- Training dynamics figure ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    epochs = np.arange(1, EPOCHS + 1)

    for col, (name, hist, best_ep) in enumerate([
        ("Softmax", sm_hist, sm_best),
        ("NN (h=32, Adam)", nn_hist, nn_best),
    ]):
        axes[0, col].plot(epochs, hist["train_loss"], label="Train")
        axes[0, col].plot(epochs, hist["val_loss"], label="Val")
        axes[0, col].axvline(best_ep + 1, color="gray", ls="--", alpha=0.6,
                             label=f"Best epoch ({best_ep+1})")
        axes[0, col].set_ylabel("CE Loss")
        axes[0, col].set_title(f"Digits — {name} Loss")
        axes[0, col].legend()
        axes[0, col].grid(True, alpha=0.3)

        axes[1, col].plot(epochs, hist["train_acc"], label="Train")
        axes[1, col].plot(epochs, hist["val_acc"], label="Val")
        axes[1, col].axvline(best_ep + 1, color="gray", ls="--", alpha=0.6)
        axes[1, col].set_xlabel("Epoch")
        axes[1, col].set_ylabel("Accuracy")
        axes[1, col].set_title(f"Digits — {name} Accuracy")
        axes[1, col].legend()
        axes[1, col].grid(True, alpha=0.3)

    fig.tight_layout()
    savefig(fig, "digits_training_curves.png")

    # --- Repeated-seed evaluation ---
    print("\n--- Repeated-Seed Evaluation (5 seeds) ---")

    print("\n  Softmax Regression:")
    sm_stats = repeated_seed_eval(X_tr, y_tr, X_val, y_val, X_te, y_te, "softmax")
    print(f"  Mean test accuracy:  {sm_stats['acc_mean']:.4f} +/- {sm_stats['acc_margin']:.4f}")
    print(f"  Mean test CE:        {sm_stats['ce_mean']:.4f} +/- {sm_stats['ce_margin']:.4f}")

    print("\n  Neural Network:")
    nn_stats = repeated_seed_eval(X_tr, y_tr, X_val, y_val, X_te, y_te, "nn")
    print(f"  Mean test accuracy:  {nn_stats['acc_mean']:.4f} +/- {nn_stats['acc_margin']:.4f}")
    print(f"  Mean test CE:        {nn_stats['ce_mean']:.4f} +/- {nn_stats['ce_margin']:.4f}")

    # --- Summary table saved to results ---
    summary = (
        "Digits Benchmark -- Repeated-Seed Results (5 seeds)\n"
        + "=" * 55 + "\n"
        + f"{'Model':<20} {'Accuracy':>20} {'Cross-Entropy':>20}\n"
        + "-" * 55 + "\n"
        + f"{'Softmax':<20} "
        + f"{sm_stats['acc_mean']:.4f} +/- {sm_stats['acc_margin']:.4f}    "
        + f"{sm_stats['ce_mean']:.4f} +/- {sm_stats['ce_margin']:.4f}\n"
        + f"{'NN (h=32, Adam)':<20} "
        + f"{nn_stats['acc_mean']:.4f} +/- {nn_stats['acc_margin']:.4f}    "
        + f"{nn_stats['ce_mean']:.4f} +/- {nn_stats['ce_margin']:.4f}\n"
    )
    print("\n" + summary)
    with open(os.path.join(RESULTS_DIR, "digits_repeated_seed.txt"), "w") as f:
        f.write(summary)

    print("Digits benchmark completed.")


if __name__ == "__main__":
    main()
