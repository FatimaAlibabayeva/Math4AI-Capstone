"""Experiments on the two synthetic datasets: Linear Gaussian and Moons.

Trains softmax regression and a one-hidden-layer neural network on each,
produces side-by-side decision boundary plots, and prints metrics.
"""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import SoftmaxRegression, NeuralNetwork
from optimizers import SGDOptimizer, AdamOptimizer
from train import train_model, evaluate
from plotting import plot_decision_boundary, savefig
from config import DATA_DIR

EPOCHS = 200
BATCH_SIZE = 64
REG = 1e-4
HIDDEN_DIM = 32


def run_dataset(name, data_file):
    """Train both models on one synthetic dataset and return results."""
    data = np.load(os.path.join(DATA_DIR, data_file))
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    num_classes = int(np.max(y_tr)) + 1

    print(f"\n  [{name}] Softmax Regression")
    sm = SoftmaxRegression(X_tr.shape[1], num_classes, seed=42)
    sm_opt = SGDOptimizer(lr=0.05)
    sm_hist, _ = train_model(
        sm, sm_opt, X_tr, y_tr, X_val, y_val, num_classes,
        epochs=EPOCHS, batch_size=BATCH_SIZE, reg=REG,
        use_best_checkpoint=False, verbose=True,
    )

    print(f"\n  [{name}] Neural Network (h={HIDDEN_DIM})")
    nn = NeuralNetwork(X_tr.shape[1], HIDDEN_DIM, num_classes, seed=42)
    nn_opt = AdamOptimizer(nn.params, lr=0.001)
    nn_hist, _ = train_model(
        nn, nn_opt, X_tr, y_tr, X_val, y_val, num_classes,
        epochs=EPOCHS, batch_size=BATCH_SIZE, reg=REG,
        use_best_checkpoint=False, verbose=True,
    )

    X_all = np.vstack([X_tr, X_val, X_te])
    y_all = np.concatenate([y_tr, y_val, y_te])

    sm_te_ce, _, sm_te_acc = evaluate(sm, X_te, y_te, num_classes, REG)
    nn_te_ce, _, nn_te_acc = evaluate(nn, X_te, y_te, num_classes, REG)

    print(f"\n  [{name}] Test results:")
    print(f"    Softmax:  CE={sm_te_ce:.4f}  Acc={sm_te_acc:.4f}")
    print(f"    NN:       CE={nn_te_ce:.4f}  Acc={nn_te_acc:.4f}")

    return {
        "sm": sm, "nn": nn,
        "sm_hist": sm_hist, "nn_hist": nn_hist,
        "X_all": X_all, "y_all": y_all,
    }


def main():
    print("=" * 60)
    print("SYNTHETIC DATASET EXPERIMENTS")
    print("=" * 60)

    gauss = run_dataset("Linear Gaussian", "linear_gaussian.npz")
    moons = run_dataset("Moons", "moons.npz")

    # --- Decision boundary figures ---
    for tag, res, ds_name in [
        ("gaussian", gauss, "Linear Gaussian"),
        ("moons", moons, "Moons"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        plot_decision_boundary(
            res["sm"], res["X_all"], res["y_all"],
            f"{ds_name} — Softmax Regression", axes[0],
        )
        plot_decision_boundary(
            res["nn"], res["X_all"], res["y_all"],
            f"{ds_name} — Neural Network (h={HIDDEN_DIM})", axes[1],
        )
        fig.tight_layout()
        savefig(fig, f"{tag}_decision_boundaries.png")

    # --- Training curves ---
    for tag, res, ds_name in [
        ("gaussian", gauss, "Linear Gaussian"),
        ("moons", moons, "Moons"),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        epochs = np.arange(1, EPOCHS + 1)

        for col, (model_name, hist) in enumerate(
            [("Softmax", res["sm_hist"]), ("NN", res["nn_hist"])]
        ):
            axes[0, col].plot(epochs, hist["train_loss"], label="Train")
            axes[0, col].plot(epochs, hist["val_loss"], label="Val")
            axes[0, col].set_ylabel("CE Loss")
            axes[0, col].set_title(f"{ds_name} — {model_name} Loss")
            axes[0, col].legend()
            axes[0, col].grid(True, alpha=0.3)

            axes[1, col].plot(epochs, hist["train_acc"], label="Train")
            axes[1, col].plot(epochs, hist["val_acc"], label="Val")
            axes[1, col].set_xlabel("Epoch")
            axes[1, col].set_ylabel("Accuracy")
            axes[1, col].set_title(f"{ds_name} — {model_name} Accuracy")
            axes[1, col].legend()
            axes[1, col].grid(True, alpha=0.3)

        fig.tight_layout()
        savefig(fig, f"{tag}_training_curves.png")

    print("\nSynthetic experiments completed.")


if __name__ == "__main__":
    main()
