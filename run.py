"""Reproduce every number and figure: python run.py   (about 20-40 minutes on one CPU)."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import confusion_matrix

from fashionvision import data, evaluate
from fashionvision.models import build_models
from fashionvision import plots

warnings.filterwarnings("ignore")
RES = Path("results")
RES.mkdir(exist_ok=True)
VAL_CACHE = RES / "validation.json"


def main():
    X, y = data.load_fashion_mnist()
    Xtr, ytr, Xte, yte = data.official_split(X, y)
    Xfit, Xval, yfit, yval = data.train_val_split(Xtr, ytr, val_size=10_000, seed=0)
    del X, y
    print(f"fit {len(Xfit)}  val {len(Xval)}  test {len(Xte)} (test untouched until the end)", flush=True)

    # 1. Model selection on the validation split (test set not used).
    val = json.loads(VAL_CACHE.read_text()) if VAL_CACHE.exists() else {}
    for name, est in build_models().items():
        if name in val:
            continue
        t = time.time()
        est.fit(Xfit, yfit)
        fit_s = time.time() - t
        pred = est.predict(Xval)
        val[name] = {**evaluate.summarize(yval, pred), "fit_seconds": round(fit_s, 1)}
        VAL_CACHE.write_text(json.dumps(val, indent=2))
        print(name, val[name], flush=True)

    ranked = sorted(val, key=lambda k: (val[k]["accuracy"], val[k]["macro_f1"]), reverse=True)
    best, runner = ranked[0], ranked[1]
    print("selected:", best, "runner-up:", runner, flush=True)

    # 2. Learning curve for the selected model (validation split).
    CK = RES / "_ckpt"
    CK.mkdir(exist_ok=True)
    lcf = CK / "lc.json"
    if lcf.exists():
        lc = json.loads(lcf.read_text())
    else:
        lc = []
        rng = np.random.default_rng(0)
        for n in (2_500, 5_000, 10_000, 20_000, 40_000):
            idx = rng.permutation(len(Xfit))[:n]
            m = clone(build_models()[best]).fit(Xfit[idx], yfit[idx])
            lc.append({"n_train": n, "val_accuracy": float((m.predict(Xval) == yval).mean())})
            print("learning curve", lc[-1], flush=True)
        lc.append({"n_train": len(Xfit), "val_accuracy": val[best]["accuracy"]})
        lcf.write_text(json.dumps(lc))

    # 3. Finalists are the models exactly as validated (fit on the 50,000 fit split);
    # the test set is scored once. See docs/methodology.md section 4 for why they are
    # not refit on all 60,000 images (the boosted model failed to train there).
    # Fitted models are pickled so a restart does not repeat a 5-minute fit.
    import pickle
    finalists = {best: None, runner: None, "logreg_pixels": None, "dummy": None}
    test, preds = {}, {}
    for name in finalists:
        pk = CK / f"fit50k_{name}.pkl"
        if pk.exists():
            m, fit_s = pickle.loads(pk.read_bytes())
        else:
            t = time.time()
            m = clone(build_models()[name]).fit(Xfit, yfit)
            fit_s = round(time.time() - t, 1)
            pk.write_bytes(pickle.dumps((m, fit_s)))
        finalists[name] = m
        preds[name] = m.predict(Xte)
        test[name] = {**evaluate.summarize(yte, preds[name]), "fit_seconds": fit_s}
        print("TEST", name, test[name], flush=True)

    correct = {k: preds[k] == yte for k in preds}
    lo, hi = evaluate.bootstrap_ci(correct[best])
    mc_runner = evaluate.mcnemar_exact(correct[best], correct[runner])
    mc_base = evaluate.mcnemar_exact(correct[best], correct["logreg_pixels"])

    # 4. Robustness: test-time shifts and noise on the finalists.
    perturb = {
        "clean": lambda A: A,
        "shift 1px": lambda A: evaluate.shift_images(A, 1, 0),
        "shift 2px": lambda A: evaluate.shift_images(A, 2, 0),
        "shift 3px": lambda A: evaluate.shift_images(A, 3, 0),
        "noise 0.1": lambda A: evaluate.add_noise(A, 0.1),
        "noise 0.2": lambda A: evaluate.add_noise(A, 0.2),
    }
    robust = {}
    for name in (best, runner, "logreg_pixels"):
        robust[name] = {p: float((finalists[name].predict(f(Xte)) == yte).mean()) for p, f in perturb.items()}
        print("robust", name, robust[name], flush=True)

    names = data.CLASS_NAMES
    metrics = {
        "dataset": {"name": "Fashion-MNIST", "train": len(Xtr), "test": len(Xte),
                    "fit_split": len(Xfit), "validation_split": len(Xval)},
        "finalists_trained_on": len(Xfit),
        "selection_validation": {k: val[k] for k in ranked},
        "selected_model": best,
        "runner_up": runner,
        "test": test,
        "selected_test_accuracy_ci95": [lo, hi],
        "mcnemar_selected_vs_runner_up": mc_runner,
        "mcnemar_selected_vs_logreg": mc_base,
        "per_class_selected": evaluate.per_class(yte, preds[best], names),
        "top_confusions_selected": evaluate.top_confusions(yte, preds[best], names),
        "learning_curve": lc,
        "robustness_test_accuracy": robust,
    }
    (RES / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    plots.model_comparison(val, RES / "01_model_comparison.png")
    plots.confusion(confusion_matrix(yte, preds[best], labels=range(10)), names, best, RES / "02_confusion_matrix.png")
    plots.per_class_f1(metrics["per_class_selected"], RES / "03_per_class_f1.png")
    plots.learning_curve(lc, best, RES / "04_learning_curve.png")
    plots.robustness(robust, RES / "05_robustness.png")
    plots.errors_grid(Xte, yte, preds[best], names, RES / "06_misclassified.png")
    plots.social_preview(Xte, yte, names, Path("docs/social-preview.png"), test[best]["accuracy"])
    print("done", flush=True)


if __name__ == "__main__":
    main()
