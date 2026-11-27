"""The eight candidate pipelines. Every one is fit on training data only."""
from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC

from .features import HOGTransformer

SEED = 0


def build_models(seed: int = SEED) -> dict:
    return {
        "dummy": DummyClassifier(strategy="most_frequent"),
        "logreg_pixels": LogisticRegression(C=0.5, max_iter=300),
        "random_forest": RandomForestClassifier(n_estimators=150, n_jobs=1, random_state=seed),
        "hist_gb_pixels": HistGradientBoostingClassifier(
            max_iter=100, learning_rate=0.1, early_stopping=False, random_state=seed
        ),
        "mlp_pixels": MLPClassifier(
            hidden_layer_sizes=(256, 128), early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=5, max_iter=60, random_state=seed,
        ),
        "svc_rbf_pca": make_pipeline(
            PCA(n_components=60, whiten=True, random_state=seed), SVC(kernel="rbf", C=10, gamma="scale")
        ),
        "hog_logreg": make_pipeline(HOGTransformer(), LogisticRegression(C=1.0, max_iter=300)),
        "hog_svc_rbf": make_pipeline(
            HOGTransformer(), PCA(n_components=100, whiten=True, random_state=seed),
            SVC(kernel="rbf", C=10, gamma="scale"),
        ),
    }
