"""Metrics, significance test, bootstrap interval and test-time perturbations."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def summarize(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def per_class(y_true, y_pred, names) -> list[dict]:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(len(names)), zero_division=0)
    return [
        {"class": n, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
        for i, n in enumerate(names)
    ]


def top_confusions(y_true, y_pred, names, k: int = 5) -> list[dict]:
    cm = confusion_matrix(y_true, y_pred, labels=range(len(names)))
    np.fill_diagonal(cm, 0)
    flat = np.dstack(np.unravel_index(np.argsort(-cm, axis=None), cm.shape))[0][:k]
    return [{"true": names[i], "predicted": names[j], "count": int(cm[i, j])} for i, j in flat]


def bootstrap_ci(correct: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap interval for accuracy from a 0/1 correctness vector."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    return float(np.quantile(accs, alpha / 2)), float(np.quantile(accs, 1 - alpha / 2))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness vectors (two-sided)."""
    a_only = int(np.sum(correct_a & ~correct_b))
    b_only = int(np.sum(~correct_a & correct_b))
    n = a_only + b_only
    p = 1.0 if n == 0 else float(binomtest(a_only, n, 0.5).pvalue)
    return {"a_only_correct": a_only, "b_only_correct": b_only, "p_value": p}


def shift_images(X: np.ndarray, dx: int, dy: int = 0) -> np.ndarray:
    """Translate flattened 28x28 images by (dx, dy) pixels, filling with zeros."""
    imgs = X.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    src_x = slice(max(0, -dx), 28 - max(0, dx))
    dst_x = slice(max(0, dx), 28 - max(0, -dx))
    src_y = slice(max(0, -dy), 28 - max(0, dy))
    dst_y = slice(max(0, dy), 28 - max(0, -dy))
    out[:, dst_y, dst_x] = imgs[:, src_y, src_x]
    return out.reshape(len(X), -1)


def add_noise(X: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.clip(X + rng.normal(0, sigma, X.shape), 0, 1).astype(X.dtype)
