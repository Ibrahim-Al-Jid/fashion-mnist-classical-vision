"""Hand-crafted image features: HOG as a scikit-learn transformer."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from skimage.feature import hog


class HOGTransformer(BaseEstimator, TransformerMixin):
    """Histogram of Oriented Gradients for flattened 28x28 grayscale images."""

    def __init__(self, orientations: int = 9, pixels_per_cell: int = 4, cells_per_block: int = 2):
        self.orientations = orientations
        self.pixels_per_cell = pixels_per_cell
        self.cells_per_block = cells_per_block

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        imgs = np.asarray(X).reshape(-1, 28, 28)
        out = np.empty((len(imgs), self.n_features()), dtype=np.float32)
        for i, im in enumerate(imgs):  # fill a preallocated array: keeps peak memory low
            out[i] = hog(
                im,
                orientations=self.orientations,
                pixels_per_cell=(self.pixels_per_cell,) * 2,
                cells_per_block=(self.cells_per_block,) * 2,
                block_norm="L2-Hys",
            )
        return out

    def n_features(self) -> int:
        cells = 28 // self.pixels_per_cell
        blocks = cells - self.cells_per_block + 1
        return blocks * blocks * self.cells_per_block ** 2 * self.orientations
