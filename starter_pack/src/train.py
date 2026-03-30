"""Mini-batch training loop with validation checkpointing."""
import numpy as np
from utils import one_hot, cross_entropy_loss, classification_accuracy


def evaluate(model, X, y, num_classes, reg=1e-4):
    """Evaluate a model.

    Returns
    -------
    ce_loss : float
        Pure cross-entropy (used for reporting and checkpoint selection).
    total_loss : float
        CE + L2 regularization (for monitoring).
    acc : float
        Classification accuracy.
    """
    Y = one_hot(y, num_classes)
    S, _ = model.forward(X)
    ce = cross_entropy_loss(S, Y)
    total = model.compute_loss(S, Y, reg)
    acc = classification_accuracy(S, y)
    return ce, total, acc


def train_model(
    model,
    optimizer,
    X_train,
    y_train,
    X_val,
    y_val,
    num_classes,
    epochs=200,
    batch_size=64,
    reg=1e-4,
    seed=42,
    use_best_checkpoint=True,
    verbose=True,
):
    """Train a model with mini-batch updates and optional best-checkpoint restore.

    Parameters
    ----------
    use_best_checkpoint : bool
        If True, restore the parameters that achieved the lowest validation
        cross-entropy during training (required for digits benchmark).

    Returns
    -------
    history : dict
        Keys: train_loss, val_loss, train_acc, val_acc (per epoch).
    best_epoch : int
        Epoch index (0-based) with the best validation CE.
    """
    rng = np.random.default_rng(seed)
    Y_train = one_hot(y_train, num_classes)
    n = X_train.shape[0]

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_ce = float("inf")
    best_params = model.get_params()
    best_epoch = 0

    for epoch in range(epochs):
        indices = rng.permutation(n)

        for start in range(0, n, batch_size):
            batch_idx = indices[start : start + batch_size]
            X_b = X_train[batch_idx]
            Y_b = Y_train[batch_idx]

            S, cache = model.forward(X_b)
            grads = model.backward(cache, Y_b, reg)
            optimizer.step(model.params, grads)

        train_ce, _, train_acc = evaluate(model, X_train, y_train, num_classes, reg)
        val_ce, _, val_acc = evaluate(model, X_val, y_val, num_classes, reg)

        history["train_loss"].append(train_ce)
        history["val_loss"].append(val_ce)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if val_ce < best_val_ce:
            best_val_ce = val_ce
            best_params = model.get_params()
            best_epoch = epoch

        if verbose and (epoch + 1) % 50 == 0:
            print(
                f"  Epoch {epoch+1:3d} | "
                f"train CE {train_ce:.4f}  acc {train_acc:.4f} | "
                f"val CE {val_ce:.4f}  acc {val_acc:.4f}"
            )

    if use_best_checkpoint:
        model.set_params(best_params)

    return history, best_epoch
