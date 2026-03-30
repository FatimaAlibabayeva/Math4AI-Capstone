"""Core mathematical utilities for the Math4AI capstone.

Implements numerically stable softmax, cross-entropy loss, one-hot encoding,
and classification metrics using only NumPy.
"""
import numpy as np


def stable_softmax(S):
    """Row-wise softmax with max-subtraction for numerical stability.

    Parameters
    ----------
    S : ndarray of shape (n, k)
        Raw logit scores, one row per example.

    Returns
    -------
    P : ndarray of shape (n, k)
        Probability vectors that sum to 1 along each row.
    """
    S_shifted = S - np.max(S, axis=1, keepdims=True)
    exp_S = np.exp(S_shifted)
    return exp_S / np.sum(exp_S, axis=1, keepdims=True)


def stable_log_softmax(S):
    """Row-wise log-softmax: log p_j = s_j - max(s) - log sum exp(s - max(s)).

    Avoids taking log of very small softmax outputs.
    """
    S_shifted = S - np.max(S, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(S_shifted), axis=1, keepdims=True))
    return S_shifted - log_sum_exp


def one_hot(y, num_classes):
    """Convert integer labels to a one-hot matrix.

    Parameters
    ----------
    y : ndarray of shape (n,)
        Integer class labels in {0, ..., num_classes-1}.
    num_classes : int

    Returns
    -------
    Y : ndarray of shape (n, num_classes)
    """
    n = len(y)
    Y = np.zeros((n, num_classes))
    Y[np.arange(n), y] = 1.0
    return Y


def cross_entropy_loss(S, Y_onehot):
    """Mean cross-entropy from logits and one-hot labels.

    L = -(1/n) sum_i sum_j Y_{ij} log softmax(S)_{ij}
    """
    log_probs = stable_log_softmax(S)
    return -np.mean(np.sum(Y_onehot * log_probs, axis=1))


def classification_accuracy(S, y):
    """Fraction of correctly classified examples from logit scores."""
    return np.mean(np.argmax(S, axis=1) == y)


def l2_weight_penalty(params, reg, weight_keys):
    """L2 regularization term: (reg/2) * sum ||W||_F^2 over weight matrices."""
    return 0.5 * reg * sum(np.sum(params[k] ** 2) for k in weight_keys)
