"""Binary logistic regression. Only NumPy is required by this module."""
import numpy as np


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.exp(-np.logaddexp(0, -z))

def binary_cross_entropy(z, y, sample_weight):
    """Weighted mean log-loss, computed directly from the logits."""
    per_row = np.logaddexp(0.0, (1.0 - 2.0 * y) * z)
    return np.dot(sample_weight, per_row) / sample_weight.sum()


def loss_and_grad(X, y, w, b, sample_weight):
    z = X @ w + b
    scale = sample_weight.sum()
    loss = binary_cross_entropy(z, y, sample_weight)
    residual = sample_weight * (sigmoid(z) - y)
    return loss, X.T @ residual / scale, residual.sum() / scale

def training_weights(y, balanced):
    if balanced:
        counts = np.bincount(y, minlength=2)
        if np.any(counts == 0):
            raise ValueError('Both classes are needed for balancing.')
        sample_weight = len(y) / (2 * counts[y])
    else:
        sample_weight = np.ones(len(y))
    return sample_weight


def fit_numpy(X, y, *, balanced=False, lr=0.15, steps=1200):
    X, y = np.asarray(X, float), np.asarray(y)
    if X.ndim != 2 or y.shape != (len(X),) or X.size == 0:
        raise ValueError("Use a nonempty 2D matrix and one label per row.")
    if not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected finite inputs and labels in {0, 1}.")
    if not isinstance(steps, int) or steps < 1 or not np.isfinite(lr) or lr <= 0:
        raise ValueError("Use a positive step count and learning rate.")
    y = y.astype(int)
    w, b = np.zeros(X.shape[1]), 0.0
    sample_weight = training_weights(y, balanced)
    history = []
    for step in range(steps + 1):
        loss, dw, db = loss_and_grad(X, y, w, b, sample_weight)
        history.append(loss)
        if step < steps:
            w -= lr * dw
            b -= lr * db
    return w, b, np.asarray(history)


def predict_score(X, model):
    w, b, _ = model
    X = np.asarray(X, float)
    if X.ndim != 2 or X.shape[1] != len(w) or not np.isfinite(X).all():
        raise ValueError("Supply a finite 2D matrix with the fitted feature count.")
    return sigmoid(X @ w + b)

def predict(X, model, cutoff=0.50):
    if not 0 <= cutoff <= 1:
        raise ValueError("Cutoff must be in [0, 1].")
    return (predict_score(X, model) >= cutoff).astype(int)
