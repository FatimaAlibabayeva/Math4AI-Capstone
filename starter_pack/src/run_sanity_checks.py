"""Implementation sanity checks: gradient verification, probability sums,
loss decrease, NaN/Inf detection, and tiny-subset overfitting."""
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from utils import stable_softmax, one_hot, cross_entropy_loss
from models import SoftmaxRegression, NeuralNetwork
from optimizers import SGDOptimizer
from config import DATA_DIR


def gradient_check(model, X, Y_onehot, reg=1e-4, num_checks=5, h=1e-5):
    """Compare analytical gradients to numerical central-difference estimates."""
    S, cache = model.forward(X)
    grads = model.backward(cache, Y_onehot, reg)

    print("  Gradient check (max relative error per parameter):")
    all_ok = True
    for key in model.params:
        param = model.params[key]
        analytical = grads[key]

        rng = np.random.default_rng(0)
        indices = [
            tuple(rng.integers(0, s) for s in param.shape) for _ in range(num_checks)
        ]

        max_rel_err = 0.0
        for idx in indices:
            old_val = param[idx]

            param[idx] = old_val + h
            S_p, _ = model.forward(X)
            loss_p = model.compute_loss(S_p, Y_onehot, reg)

            param[idx] = old_val - h
            S_m, _ = model.forward(X)
            loss_m = model.compute_loss(S_m, Y_onehot, reg)

            param[idx] = old_val

            numerical = (loss_p - loss_m) / (2.0 * h)
            denom = max(abs(analytical[idx]), abs(numerical), 1e-8)
            rel_err = abs(analytical[idx] - numerical) / denom
            max_rel_err = max(max_rel_err, rel_err)

        status = "PASS" if max_rel_err < 1e-4 else "FAIL"
        if max_rel_err >= 1e-4:
            all_ok = False
        print(f"    {key:4s}: max rel error = {max_rel_err:.2e}  [{status}]")
    return all_ok


def probability_sum_check(model, X):
    """Verify that softmax outputs sum to 1 for every example."""
    S, _ = model.forward(X)
    P = stable_softmax(S)
    sums = np.sum(P, axis=1)
    max_dev = np.max(np.abs(sums - 1.0))
    ok = max_dev < 1e-10
    print(f"  Probability sum check: max |sum - 1| = {max_dev:.2e}  [{'PASS' if ok else 'FAIL'}]")
    return ok


def loss_decrease_check(model, X, y, num_classes, steps=30):
    """Train on a tiny batch for a few steps and verify loss decreases."""
    Y = one_hot(y, num_classes)
    opt = SGDOptimizer(lr=0.01)
    losses = []
    for _ in range(steps):
        S, cache = model.forward(X)
        loss = model.compute_loss(S, Y, reg=0.0)
        losses.append(loss)
        grads = model.backward(cache, Y, reg=0.0)
        opt.step(model.params, grads)

    decreased = losses[-1] < losses[0]
    print(
        f"  Loss decrease check: {losses[0]:.4f} -> {losses[-1]:.4f}  "
        f"[{'PASS' if decreased else 'FAIL'}]"
    )
    return decreased


def nan_inf_check(model, X, Y_onehot, reg=1e-4):
    """Check for NaN or Inf in forward/backward outputs."""
    S, cache = model.forward(X)
    grads = model.backward(cache, Y_onehot, reg)

    ok = True
    for name, arr in [("scores", S)] + [(k, v) for k, v in grads.items()]:
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            print(f"  NaN/Inf check: {name} contains bad values  [FAIL]")
            ok = False
    if ok:
        print("  NaN/Inf check: all outputs clean  [PASS]")
    return ok


def tiny_overfit_check(model, X, y, num_classes, epochs=200):
    """Overfit a very small subset — expect near-zero loss and 100% accuracy."""
    Y = one_hot(y, num_classes)
    opt = SGDOptimizer(lr=0.05)
    for _ in range(epochs):
        S, cache = model.forward(X)
        grads = model.backward(cache, Y, reg=0.0)
        opt.step(model.params, grads)

    S_final, _ = model.forward(X)
    loss = cross_entropy_loss(S_final, Y)
    acc = np.mean(np.argmax(S_final, axis=1) == y)
    ok = acc >= 0.99 and loss < 0.1
    print(
        f"  Tiny overfit check: loss={loss:.4f}  acc={acc:.4f}  "
        f"[{'PASS' if ok else 'FAIL'}]"
    )
    return ok


def main():
    print("=" * 60)
    print("SANITY CHECKS")
    print("=" * 60)

    lg = np.load(os.path.join(DATA_DIR, "linear_gaussian.npz"))
    X_small = lg["X_train"][:10]
    y_small = lg["y_train"][:10]
    k = int(np.max(y_small)) + 1
    Y_small = one_hot(y_small, k)

    print("\n--- Softmax Regression ---")
    sm = SoftmaxRegression(X_small.shape[1], k, seed=0)
    gradient_check(sm, X_small, Y_small)
    probability_sum_check(sm, X_small)
    nan_inf_check(sm, X_small, Y_small)

    sm_ld = SoftmaxRegression(X_small.shape[1], k, seed=7)
    loss_decrease_check(sm_ld, X_small, y_small, k)

    sm2 = SoftmaxRegression(X_small.shape[1], k, seed=1)
    tiny_overfit_check(sm2, X_small, y_small, k)

    print("\n--- Neural Network ---")
    nn = NeuralNetwork(X_small.shape[1], 8, k, seed=0)
    gradient_check(nn, X_small, Y_small)
    probability_sum_check(nn, X_small)
    nan_inf_check(nn, X_small, Y_small)

    nn_ld = NeuralNetwork(X_small.shape[1], 8, k, seed=7)
    loss_decrease_check(nn_ld, X_small, y_small, k)

    nn2 = NeuralNetwork(X_small.shape[1], 8, k, seed=1)
    tiny_overfit_check(nn2, X_small, y_small, k)

    # Also verify on digits (10-class)
    print("\n--- Neural Network on Digits (10-class) ---")
    dig = np.load(os.path.join(DATA_DIR, "digits_data.npz"))
    sp = np.load(os.path.join(DATA_DIR, "digits_split_indices.npz"))
    X_dig = dig["X"][sp["train_idx"][:15]]
    y_dig = dig["y"][sp["train_idx"][:15]]
    k_dig = 10
    Y_dig = one_hot(y_dig, k_dig)
    nn_dig = NeuralNetwork(64, 32, k_dig, seed=0)
    gradient_check(nn_dig, X_dig, Y_dig)
    probability_sum_check(nn_dig, X_dig)
    nan_inf_check(nn_dig, X_dig, Y_dig)

    nn_dig2 = NeuralNetwork(64, 32, k_dig, seed=1)
    tiny_overfit_check(nn_dig2, X_dig, y_dig, k_dig, epochs=500)

    print("\nAll sanity checks completed.")


if __name__ == "__main__":
    main()
