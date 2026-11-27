"""Figures written by run.py."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

C = {"blue": "#2b6cb0", "grey": "#a0aec0", "red": "#c53030", "dark": "#1a202c"}


def model_comparison(val: dict, path):
    names = sorted(val, key=lambda k: val[k]["accuracy"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].barh(names, [val[n]["accuracy"] for n in names], color=C["blue"])
    ax[0].set_xlim(0.0, 1.0); ax[0].set_title("Validation accuracy (10,000 held-out training images)")
    for i, n in enumerate(names):
        ax[0].text(val[n]["accuracy"] + 0.005, i, f'{val[n]["accuracy"]:.3f}', va="center", fontsize=8)
    ax[1].barh(names, [val[n]["fit_seconds"] for n in names], color=C["grey"])
    ax[1].set_xscale("log"); ax[1].set_title("Fit time on 50,000 images (s, log scale, 1 CPU)")
    ax[1].set_yticklabels([])
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def confusion(cm, names, model, path):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(names, rotation=60, ha="right"); ax.set_yticklabels(names)
    for i in range(10):
        for j in range(10):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if cmn[i, j] > 0.5 else C["dark"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"Test confusion matrix, row-normalised ({model})")
    fig.colorbar(im, fraction=0.046); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def per_class_f1(rows, path):
    rows = sorted(rows, key=lambda r: r["f1"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([r["class"] for r in rows], [r["f1"] for r in rows], color=C["blue"])
    for i, r in enumerate(rows):
        ax.text(r["f1"] + 0.004, i, f'{r["f1"]:.3f}', va="center", fontsize=8)
    ax.set_xlim(0.5, 1.02); ax.set_title("Test F1 per class (selected model)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def learning_curve(lc, model, path):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot([p["n_train"] for p in lc], [p["val_accuracy"] for p in lc], "o-", color=C["blue"])
    ax.set_xscale("log"); ax.set_xlabel("Training images (log scale)"); ax.set_ylabel("Validation accuracy")
    ax.set_title(f"Learning curve ({model})"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def robustness(robust, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, d in robust.items():
        ax.plot(list(d), list(d.values()), "o-", label=name)
    ax.set_ylabel("Test accuracy"); ax.set_title("Accuracy under test-time shifts and noise (models trained on clean images)")
    ax.title.set_fontsize(10); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def errors_grid(X, y, pred, names, path, n=24):
    bad = np.where(pred != y)[0][:n]
    fig, axs = plt.subplots(3, 8, figsize=(12, 5.2))
    for a, i in zip(axs.ravel(), bad):
        a.imshow(X[i].reshape(28, 28), cmap="gray"); a.axis("off")
        a.set_title(f"true {names[y[i]]}\npred {names[pred[i]]}", fontsize=7)
    fig.suptitle("First 24 misclassified test images (selected model)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def social_preview(X, y, names, path, acc, model_label='gradient boosting'):
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100, facecolor="#0f172a")
    fig.text(0.05, 0.80, "Fashion-MNIST", color="white", fontsize=44, fontweight="bold")
    fig.text(0.05, 0.66, "Classical machine learning, no deep learning", color="#cbd5e1", fontsize=20)
    fig.text(0.05, 0.54, f"Test accuracy {acc*100:.1f}% with {model_label}", color="#93c5fd", fontsize=20)
    fig.text(0.05, 0.12, "8 models, validation-only selection, McNemar test, robustness checks", color="#94a3b8", fontsize=14)
    idx = [int(np.where(y == c)[0][0]) for c in range(10)]
    for k, i in enumerate(idx):
        r, c = divmod(k, 5)
        ax = fig.add_axes([0.62 + c * 0.075, 0.62 - r * 0.2, 0.07, 0.14])
        ax.imshow(X[i].reshape(28, 28), cmap="gray"); ax.axis("off")
    fig.savefig(path, facecolor=fig.get_facecolor()); plt.close(fig)
