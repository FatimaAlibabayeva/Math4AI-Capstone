"""Track A: PCA/SVD and Input Geometry.

1. Scree plot of singular values / explained variance
2. 2-D PCA projection of the digits data, coloured by class
3. Softmax regression at fixed PCA dimensions m in {10, 20, 40}
4. Brief comparison to full-dimensional softmax baseline
"""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import SoftmaxRegression
from optimizers import SGDOptimizer
from train import train_model, evaluate
from plotting import savefig
from config import DATA_DIR, RESULTS_DIR

EPOCHS = 200
BATCH_SIZE = 64
REG = 1e-4
NUM_CLASSES = 10
PCA_DIMS = [10, 20, 40]


def load_digits():
    dig = np.load(os.path.join(DATA_DIR, "digits_data.npz"))
    sp = np.load(os.path.join(DATA_DIR, "digits_split_indices.npz"))
    X, y = dig["X"], dig["y"]
    return (
        X, y,
        sp["train_idx"], sp["val_idx"], sp["test_idx"],
    )


def pca_via_svd(X_train, X_val, X_test, m):
    """Project data to top-m principal components using SVD.

    Centres using the training mean, then uses np.linalg.svd on the
    centred training matrix to obtain the projection.
    """
    mean = np.mean(X_train, axis=0)
    X_c = X_train - mean

    U, S, Vt = np.linalg.svd(X_c, full_matrices=False)
    V_m = Vt[:m].T  # (d, m)

    X_tr_proj = (X_train - mean) @ V_m
    X_val_proj = (X_val - mean) @ V_m
    X_te_proj = (X_test - mean) @ V_m
    return X_tr_proj, X_val_proj, X_te_proj, S, Vt, mean


def main():
    print("=" * 60)
    print("TRACK A: PCA / SVD ANALYSIS")
    print("=" * 60)

    X_all, y_all, tr_idx, val_idx, te_idx = load_digits()
    X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    X_te, y_te = X_all[te_idx], y_all[te_idx]

    # Full SVD for scree plot and 2-D projection
    _, _, _, S_vals, Vt_full, mean = pca_via_svd(X_tr, X_val, X_te, 64)

    # ---- 1. Scree plot ----
    explained_var = S_vals ** 2 / np.sum(S_vals ** 2)
    cumulative = np.cumsum(explained_var)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.bar(range(1, len(explained_var) + 1), explained_var, color="steelblue", alpha=0.8)
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Fraction of Variance Explained")
    ax1.set_title("Scree Plot — Individual Variance")
    ax1.set_xlim(0.5, len(explained_var) + 0.5)
    ax1.grid(True, alpha=0.3)

    ax2.plot(range(1, len(cumulative) + 1), cumulative, "o-", markersize=3, color="steelblue")
    ax2.axhline(0.95, color="gray", ls="--", alpha=0.6, label="95% variance")
    n_95 = np.searchsorted(cumulative, 0.95) + 1
    ax2.axvline(n_95, color="tomato", ls="--", alpha=0.6, label=f"m={n_95}")
    ax2.set_xlabel("Number of Components")
    ax2.set_ylabel("Cumulative Variance Explained")
    ax2.set_title("Scree Plot — Cumulative Variance")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    savefig(fig, "pca_scree_plot.png")
    print(f"  Components for 95% variance: {n_95}")

    # ---- 2. 2-D PCA visualisation ----
    V2 = Vt_full[:2].T
    X_all_2d = (X_all - mean) @ V2

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(X_all_2d[:, 0], X_all_2d[:, 1], c=y_all,
                         cmap="tab10", s=8, alpha=0.7)
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Digits — 2-D PCA Projection")
    cbar = fig.colorbar(scatter, ax=ax, ticks=range(10))
    cbar.set_label("Digit Class")
    fig.tight_layout()
    savefig(fig, "pca_2d_projection.png")

    # ---- 3. Softmax at PCA dimensions {10, 20, 40} + full (64) ----
    print("\n  Softmax accuracy at different PCA dimensions:")
    results = []

    # Full-dimensional baseline
    sm_full = SoftmaxRegression(64, NUM_CLASSES, seed=42)
    opt_full = SGDOptimizer(lr=0.05)
    _, best_full = train_model(
        sm_full, opt_full, X_tr, y_tr, X_val, y_val, NUM_CLASSES,
        epochs=EPOCHS, batch_size=BATCH_SIZE, reg=REG, seed=42,
        use_best_checkpoint=True, verbose=False,
    )
    full_ce, _, full_acc = evaluate(sm_full, X_te, y_te, NUM_CLASSES, REG)
    results.append(("Full (d=64)", 64, full_ce, full_acc, best_full))
    print(f"    Full (d=64):  CE={full_ce:.4f}  Acc={full_acc:.4f}")

    for m in PCA_DIMS:
        X_tr_m, X_val_m, X_te_m, _, _, _ = pca_via_svd(X_tr, X_val, X_te, m)
        sm_m = SoftmaxRegression(m, NUM_CLASSES, seed=42)
        opt_m = SGDOptimizer(lr=0.05)
        _, best_m = train_model(
            sm_m, opt_m, X_tr_m, y_tr, X_val_m, y_val, NUM_CLASSES,
            epochs=EPOCHS, batch_size=BATCH_SIZE, reg=REG, seed=42,
            use_best_checkpoint=True, verbose=False,
        )
        te_ce, _, te_acc = evaluate(sm_m, X_te_m, y_te, NUM_CLASSES, REG)
        results.append((f"PCA m={m}", m, te_ce, te_acc, best_m))
        print(f"    PCA m={m:2d}:    CE={te_ce:.4f}  Acc={te_acc:.4f}")

    # ---- Figure: bar chart of accuracy vs PCA dim ----
    dims = [r[1] for r in results]
    accs = [r[3] for r in results]
    ces = [r[2] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    bar_labels = [r[0] for r in results]
    x_pos = np.arange(len(results))

    ax1.bar(x_pos, accs, color="steelblue", alpha=0.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(bar_labels, rotation=15, ha="right")
    ax1.set_ylabel("Test Accuracy")
    ax1.set_title("Softmax Accuracy vs. Input Dimension")
    ax1.set_ylim(min(accs) - 0.05, 1.0)
    ax1.grid(True, alpha=0.3, axis="y")

    ax2.bar(x_pos, ces, color="tomato", alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bar_labels, rotation=15, ha="right")
    ax2.set_ylabel("Test Cross-Entropy")
    ax2.set_title("Softmax CE vs. Input Dimension")
    ax2.grid(True, alpha=0.3, axis="y")

    fig.tight_layout()
    savefig(fig, "pca_softmax_comparison.png")

    # ---- Save results ----
    lines = ["Track A: PCA Softmax Comparison\n", "=" * 50 + "\n"]
    lines.append(f"{'Config':<18s} {'Dim':>4s} {'Test CE':>10s} {'Test Acc':>10s} {'Best Ep':>8s}\n")
    lines.append("-" * 50 + "\n")
    for name, d, ce, acc, ep in results:
        lines.append(f"{name:<18s} {d:>4d} {ce:>10.4f} {acc:>10.4f} {ep:>8d}\n")
    with open(os.path.join(RESULTS_DIR, "track_a_pca.txt"), "w") as f:
        f.writelines(lines)

    print("\nTrack A completed.")


if __name__ == "__main__":
    main()
