"""Required ablation studies:
1. Capacity ablation on moons (hidden widths {2, 8, 32})
2. Optimizer study on digits (SGD, Momentum, Adam)
3. Failure-case analysis
"""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import SoftmaxRegression, NeuralNetwork
from optimizers import SGDOptimizer, MomentumOptimizer, AdamOptimizer
from train import train_model, evaluate
from plotting import plot_decision_boundary, plot_multi_training_curves, savefig
from config import DATA_DIR, RESULTS_DIR

EPOCHS_DIGITS = 200
EPOCHS_SYNTHETIC = 500
BATCH_SIZE = 64
REG = 1e-4
NUM_CLASSES_DIGITS = 10


# ------------------------------------------------------------------ #
#  1. Capacity ablation on moons                                      #
# ------------------------------------------------------------------ #
def capacity_ablation():
    print("\n--- Capacity Ablation on Moons ---")
    data = np.load(os.path.join(DATA_DIR, "moons.npz"))
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    nc = int(np.max(y_tr)) + 1
    X_all = np.vstack([X_tr, X_val, X_te])
    y_all = np.concatenate([y_tr, y_val, y_te])

    widths = [2, 8, 32]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for i, h in enumerate(widths):
        print(f"\n  h={h}")
        nn = NeuralNetwork(2, h, nc, seed=42)
        opt = AdamOptimizer(nn.params, lr=0.001)
        hist, _ = train_model(
            nn, opt, X_tr, y_tr, X_val, y_val, nc,
            epochs=EPOCHS_SYNTHETIC, batch_size=BATCH_SIZE, reg=REG,
            use_best_checkpoint=False, verbose=True,
        )
        te_ce, _, te_acc = evaluate(nn, X_te, y_te, nc, REG)
        print(f"  Test CE={te_ce:.4f}  Acc={te_acc:.4f}")

        plot_decision_boundary(nn, X_all, y_all,
                               f"Moons — NN h={h}\nacc={te_acc:.3f}", axes[i])

    fig.suptitle("Capacity Ablation: Effect of Hidden Width on Moons", fontsize=14, y=1.02)
    fig.tight_layout()
    savefig(fig, "capacity_ablation_moons.png")


# ------------------------------------------------------------------ #
#  2. Optimizer study on digits                                        #
# ------------------------------------------------------------------ #
def optimizer_study():
    print("\n--- Optimizer Study on Digits ---")
    dig = np.load(os.path.join(DATA_DIR, "digits_data.npz"))
    sp = np.load(os.path.join(DATA_DIR, "digits_split_indices.npz"))
    X, y = dig["X"], dig["y"]
    X_tr, y_tr = X[sp["train_idx"]], y[sp["train_idx"]]
    X_val, y_val = X[sp["val_idx"]], y[sp["val_idx"]]
    X_te, y_te = X[sp["test_idx"]], y[sp["test_idx"]]

    optimizer_configs = [
        ("SGD (lr=0.05)", lambda p: SGDOptimizer(lr=0.05)),
        ("Momentum (lr=0.05, mu=0.9)", lambda p: MomentumOptimizer(p, lr=0.05, mu=0.9)),
        ("Adam (lr=0.001)", lambda p: AdamOptimizer(p, lr=0.001)),
    ]

    histories, labels = [], []
    results_lines = ["Optimizer Study -- Digits (NN h=32)\n", "=" * 60 + "\n"]

    for name, make_opt in optimizer_configs:
        print(f"\n  {name}")
        nn = NeuralNetwork(64, 32, NUM_CLASSES_DIGITS, seed=42)
        opt = make_opt(nn.params)
        hist, best_ep = train_model(
            nn, opt, X_tr, y_tr, X_val, y_val, NUM_CLASSES_DIGITS,
            epochs=EPOCHS_DIGITS, batch_size=BATCH_SIZE, reg=REG, seed=42,
            use_best_checkpoint=True, verbose=True,
        )
        te_ce, _, te_acc = evaluate(nn, X_te, y_te, NUM_CLASSES_DIGITS, REG)
        print(f"  Best epoch: {best_ep}  Test CE={te_ce:.4f}  Acc={te_acc:.4f}")

        histories.append(hist)
        labels.append(name)
        results_lines.append(
            f"{name:<35s}  best_ep={best_ep:3d}  "
            f"test CE={te_ce:.4f}  test acc={te_acc:.4f}\n"
        )

    plot_multi_training_curves(
        histories, labels, "Optimizer Study — Digits NN (h=32)",
        "optimizer_study_digits.png",
    )

    with open(os.path.join(RESULTS_DIR, "optimizer_study.txt"), "w") as f:
        f.writelines(results_lines)

    return histories, labels


# ------------------------------------------------------------------ #
#  3. Failure-case analysis                                           #
# ------------------------------------------------------------------ #
def failure_case():
    """Demonstrate under-capacity failure: NN with h=2 on digits.

    With only 2 hidden units and 10 output classes, the network
    bottleneck severely limits representational capacity.
    """
    print("\n--- Failure Case: Under-Capacity NN (h=2) on Digits ---")
    dig = np.load(os.path.join(DATA_DIR, "digits_data.npz"))
    sp = np.load(os.path.join(DATA_DIR, "digits_split_indices.npz"))
    X, y = dig["X"], dig["y"]
    X_tr, y_tr = X[sp["train_idx"]], y[sp["train_idx"]]
    X_val, y_val = X[sp["val_idx"]], y[sp["val_idx"]]
    X_te, y_te = X[sp["test_idx"]], y[sp["test_idx"]]

    # Under-capacity model
    nn_small = NeuralNetwork(64, 2, NUM_CLASSES_DIGITS, seed=42)
    opt_small = AdamOptimizer(nn_small.params, lr=0.001)
    hist_small, best_small = train_model(
        nn_small, opt_small, X_tr, y_tr, X_val, y_val, NUM_CLASSES_DIGITS,
        epochs=EPOCHS_DIGITS, batch_size=BATCH_SIZE, reg=REG, seed=42,
        use_best_checkpoint=True, verbose=True,
    )
    te_ce_s, _, te_acc_s = evaluate(nn_small, X_te, y_te, NUM_CLASSES_DIGITS, REG)

    # Reference: adequate-capacity model
    nn_ref = NeuralNetwork(64, 32, NUM_CLASSES_DIGITS, seed=42)
    opt_ref = AdamOptimizer(nn_ref.params, lr=0.001)
    hist_ref, best_ref = train_model(
        nn_ref, opt_ref, X_tr, y_tr, X_val, y_val, NUM_CLASSES_DIGITS,
        epochs=EPOCHS_DIGITS, batch_size=BATCH_SIZE, reg=REG, seed=42,
        use_best_checkpoint=True, verbose=False,
    )
    te_ce_r, _, te_acc_r = evaluate(nn_ref, X_te, y_te, NUM_CLASSES_DIGITS, REG)

    # Also compare to softmax baseline
    sm_ref = SoftmaxRegression(64, NUM_CLASSES_DIGITS, seed=42)
    opt_sm = SGDOptimizer(lr=0.05)
    hist_sm, best_sm = train_model(
        sm_ref, opt_sm, X_tr, y_tr, X_val, y_val, NUM_CLASSES_DIGITS,
        epochs=EPOCHS_DIGITS, batch_size=BATCH_SIZE, reg=REG, seed=42,
        use_best_checkpoint=True, verbose=False,
    )
    te_ce_sm, _, te_acc_sm = evaluate(sm_ref, X_te, y_te, NUM_CLASSES_DIGITS, REG)

    print(f"\n  NN h=2:   Test CE={te_ce_s:.4f}  Acc={te_acc_s:.4f}  (best ep {best_small})")
    print(f"  NN h=32:  Test CE={te_ce_r:.4f}  Acc={te_acc_r:.4f}  (best ep {best_ref})")
    print(f"  Softmax:  Test CE={te_ce_sm:.4f}  Acc={te_acc_sm:.4f}  (best ep {best_sm})")

    # Figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    epochs = np.arange(1, EPOCHS_DIGITS + 1)

    for hist, label in [
        (hist_sm, f"Softmax (acc={te_acc_sm:.3f})"),
        (hist_small, f"NN h=2 (acc={te_acc_s:.3f})"),
        (hist_ref, f"NN h=32 (acc={te_acc_r:.3f})"),
    ]:
        axes[0].plot(epochs, hist["val_loss"], label=label)
        axes[1].plot(epochs, hist["val_acc"], label=label)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation CE Loss")
    axes[0].set_title("Failure Case: Under-Capacity NN — Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation Accuracy")
    axes[1].set_title("Failure Case: Under-Capacity NN — Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    savefig(fig, "failure_case_undercapacity.png")


def main():
    print("=" * 60)
    print("ABLATION STUDIES")
    print("=" * 60)
    capacity_ablation()
    optimizer_study()
    failure_case()
    print("\nAll ablation studies completed.")


if __name__ == "__main__":
    main()
