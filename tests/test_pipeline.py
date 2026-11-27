import numpy as np
import pytest
from sklearn.base import clone

from fashionvision import data, evaluate
from fashionvision.features import HOGTransformer
from fashionvision.models import build_models


def fake_images(n=200, seed=0):
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 10
    X = rng.random((n, 784)).astype(np.float32) * 0.2
    for c in range(10):  # class-dependent bright band so the task is learnable
        X[y == c, c * 70:(c * 70) + 40] += 0.8
    return np.clip(X, 0, 1), y


def test_hog_shape_matches_formula():
    X, _ = fake_images(5)
    h = HOGTransformer()
    assert h.fit_transform(X).shape == (5, h.n_features()) == (5, 1296)


def test_official_split_check_accepts_and_rejects():
    y = np.concatenate([np.repeat(np.arange(10), 6000), np.repeat(np.arange(10), 1000)])
    data.check_official_split(y)
    bad = y.copy(); bad[0], bad[-1] = bad[-1], bad[0]
    with pytest.raises(ValueError):
        data.check_official_split(bad)
    with pytest.raises(ValueError):
        data.check_official_split(y[:100])


def test_train_val_split_is_disjoint_and_stratified():
    X = np.arange(2000, dtype=np.float32).reshape(-1, 1); y = np.arange(2000) % 10
    Xa, Xb, ya, yb = data.train_val_split(X, y, val_size=500)
    assert not set(Xa.ravel()) & set(Xb.ravel())
    assert len(Xb) == 500 and np.all(np.bincount(yb) == 50)


@pytest.mark.parametrize("name", ["logreg_pixels", "hog_logreg", "svc_rbf_pca", "dummy"])
def test_models_fit_and_beat_chance_on_toy_data(name):
    X, y = fake_images(300)
    m = clone(build_models()[name])
    if name == "svc_rbf_pca":
        m.set_params(pca__n_components=20)
    m.fit(X[:200], y[:200])
    acc = (m.predict(X[200:]) == y[200:]).mean()
    assert acc >= 0.1 if name == "dummy" else acc > 0.5


def test_shift_moves_pixels_and_pads_with_zero():
    X = np.ones((1, 784), dtype=np.float32)
    s = evaluate.shift_images(X, 3, 0).reshape(28, 28)
    assert s[:, :3].sum() == 0 and s[:, 3:].min() == 1
    assert np.array_equal(evaluate.shift_images(X, 0, 0), X)


def test_noise_is_seeded_and_clipped():
    X = np.full((4, 784), 0.5, dtype=np.float32)
    a, b = evaluate.add_noise(X, 0.3, seed=1), evaluate.add_noise(X, 0.3, seed=1)
    assert np.array_equal(a, b) and a.min() >= 0 and a.max() <= 1 and not np.array_equal(a, X)


def test_mcnemar_exact_known_values():
    a = np.array([1] * 8 + [0] * 2, dtype=bool); b = np.zeros(10, dtype=bool); b[8:] = False
    r = evaluate.mcnemar_exact(a, b)
    assert (r["a_only_correct"], r["b_only_correct"]) == (8, 0)
    assert r["p_value"] == pytest.approx(2 * 0.5 ** 8)
    assert evaluate.mcnemar_exact(a, a)["p_value"] == 1.0


def test_bootstrap_ci_contains_point_estimate():
    c = np.random.default_rng(0).random(1000) < 0.9
    lo, hi = evaluate.bootstrap_ci(c, n_boot=500)
    assert lo < c.mean() < hi and hi - lo < 0.06


def test_top_confusions_ignores_diagonal():
    y = np.array([0, 0, 1, 1, 1]); p = np.array([0, 1, 1, 0, 0])
    t = evaluate.top_confusions(y, p, ["a", "b"], k=1)[0]
    assert (t["true"], t["predicted"], t["count"]) == ("b", "a", 2)
