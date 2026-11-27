"""Loading and splitting Fashion-MNIST (Zalando Research, 70,000 28x28 images)."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]
N_TRAIN_OFFICIAL = 60_000
IMG_SHAPE = (28, 28)


def load_fashion_mnist(data_home: str = "data/raw"):
    """Return (X, y) with X float32 in [0, 1], shape (70000, 784), y int64.

    The OpenML copy stores the official 60,000 training images first and the
    10,000 test images last. `check_official_split` verifies that against the
    class balance of the official sets (6,000 and 1,000 images per class).
    """
    from sklearn.datasets import fetch_openml

    ds = fetch_openml("Fashion-MNIST", as_frame=False, data_home=data_home, parser="auto")
    X = ds.data.astype(np.float32)
    y = ds.target.astype(np.int64)
    del ds
    X /= 255.0
    check_official_split(y)
    return X, y


def check_official_split(y: np.ndarray) -> None:
    """Raise if the first 60,000 / last 10,000 rows are not the official sets."""
    if len(y) != 70_000:
        raise ValueError(f"expected 70,000 rows, got {len(y)}")
    tr = np.bincount(y[:N_TRAIN_OFFICIAL], minlength=10)
    te = np.bincount(y[N_TRAIN_OFFICIAL:], minlength=10)
    if not (np.all(tr == 6000) and np.all(te == 1000)):
        raise ValueError("row order does not match the official 60k/10k split")


def official_split(X: np.ndarray, y: np.ndarray):
    """Official train (first 60,000) and test (last 10,000) sets."""
    return X[:N_TRAIN_OFFICIAL], y[:N_TRAIN_OFFICIAL], X[N_TRAIN_OFFICIAL:], y[N_TRAIN_OFFICIAL:]


def train_val_split(X, y, val_size: int = 10_000, seed: int = 0):
    """Stratified split of the training set. The test set is never involved."""
    return train_test_split(X, y, test_size=val_size, stratify=y, random_state=seed)


def to_images(X: np.ndarray) -> np.ndarray:
    return X.reshape(-1, *IMG_SHAPE)
