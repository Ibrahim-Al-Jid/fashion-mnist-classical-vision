# Fashion-MNIST with Classical Machine Learning

**English** | [العربية](README.ar.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

How far does classical machine learning get on image classification, with no deep-learning framework and no GPU? This project compares eight scikit-learn pipelines on Fashion-MNIST (70,000 grayscale product photos, 10 classes), picks one using a validation split only, and scores the official test set once. It then asks three questions that accuracy alone does not answer: is the winner really better than the runner-up, how much does each model rely on exact pixel position, and would more data help?

## At a glance

| Item | Value |
| --- | --- |
| Task | 10-class image classification (28 x 28 grayscale) |
| Dataset | Fashion-MNIST, 60,000 train / 10,000 test, balanced |
| Models compared | Dummy, logistic regression, random forest, histogram gradient boosting, MLP, RBF SVM on PCA, logistic regression on HOG, RBF SVM on HOG + PCA |
| Selected on validation | Histogram gradient boosting on raw pixels (validation accuracy 0.9035) |
| Test accuracy | **0.8936** (95% bootstrap interval 0.887 to 0.900), macro-F1 0.893 |
| Baselines on test | Dummy 0.100, logistic regression 0.844 |
| Tests | 12 unit tests (`pytest`) |
| Licence | MIT |

## Results

### Model selection (validation, 10,000 held-out training images)

All models fit on 50,000 images. The test set is not used here.

| Model | Input | Validation accuracy | Macro-F1 | Fit time (s) |
| --- | --- | --- | --- | --- |
| Histogram gradient boosting | pixels | **0.9035** | 0.903 | 329 |
| MLP (256-128) | pixels | 0.8997 | 0.900 | 55 |
| RBF SVM | HOG + PCA(100) | 0.8949 | 0.895 | 92 |
| RBF SVM | PCA(60) | 0.8947 | 0.894 | 40 |
| Logistic regression | HOG | 0.8886 | 0.889 | 88 |
| Random forest | pixels | 0.8824 | 0.881 | 100 |
| Logistic regression | pixels | 0.8553 | 0.854 | 45 |
| Dummy (most frequent) | pixels | 0.1000 | 0.018 | 0 |

The top four models are within 1 point of each other, which is inside what a different validation split could change. Fit times come from a shared single CPU and are an order of magnitude, not a benchmark.

![Model comparison](results/01_model_comparison.png)

### Test set (official 10,000 images, scored once)

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| Histogram gradient boosting (selected) | **0.8936** | 0.8934 |
| MLP (runner-up) | 0.8887 | 0.8887 |
| Logistic regression, pixels | 0.8437 | 0.8428 |
| Dummy | 0.1000 | 0.0182 |

* **Selected vs the runner-up:** exact McNemar test, p = 0.091 (427 images only the boosted model gets right, 378 only the MLP). That is not significant at the usual 5% level. The two models are a tie on this evidence, and the selection of boosting rests on a validation lead of 0.4 points.
* **Selected vs logistic regression:** p = 7e-61 (730 against 231). The gap of 5 points is real.
* **Per class:** trousers (F1 0.982), sandals (0.977) and bags (0.976) are close to solved. Shirt is the weak class (F1 0.694): 127 shirts are called T-shirt/top and 94 are called pullover. Coat versus pullover is the next biggest confusion (85 and 81).

![Confusion matrix](results/02_confusion_matrix.png)

### What helped and what did not

* **HOG features help a linear model a lot** (logistic regression 0.855 to 0.889 on validation), **but not a kernel model**: the RBF SVM scores 0.8949 on HOG + PCA and 0.8947 on plain PCA. The kernel already captures the shape information that HOG supplies.
* **More data would still help a little.** Validation accuracy of the selected model goes from 0.841 at 2,500 images to 0.9035 at 50,000, and was still rising at the end (0.9008 at 40,000).

![Learning curve](results/04_learning_curve.png)

### Robustness (models trained on clean images)

| Model | Clean | Shift 1 px | Shift 2 px | Shift 3 px | Noise 0.1 | Noise 0.2 |
| --- | --- | --- | --- | --- | --- | --- |
| Gradient boosting | 0.894 | 0.838 | 0.682 | 0.440 | 0.698 | 0.545 |
| MLP | 0.889 | 0.810 | 0.528 | 0.306 | 0.847 | 0.691 |
| Logistic regression | 0.844 | 0.744 | 0.502 | 0.295 | 0.815 | 0.728 |

The model that wins on clean images is not the best everywhere. Boosting holds up best against shifts but is the most fragile against pixel noise: at noise sigma 0.1 it falls to 0.698 while the MLP keeps 0.847, and at sigma 0.2 even logistic regression beats it. Trees split on exact pixel intensities, and noise moves every intensity. If the inputs are noisy, the validation winner would not be the model to ship. These are synthetic perturbations of a clean benchmark, not a claim about real camera images.

![Robustness](results/05_robustness.png)

## A training failure, kept in the record

The first version of the experiment refit the finalists on all 60,000 training images. For the boosted model that refit failed: accuracy on its own training images was 0.894 (0.996 when the same settings are fit on 50,000 images) and test accuracy was 0.811. A separate diagnostic run reproduced it. The cause was not isolated. The test set had already been scored once, so instead of tuning until the refit worked, the protocol was changed openly: the reported models are the validated 50,000-image models. The failed attempt is kept in [`results/refit60k_first_attempt_metrics.json`](results/refit60k_first_attempt_metrics.json) and explained in [`docs/methodology.md`](docs/methodology.md). The consequence is that the final models use 50,000 of the 60,000 training images.

## Repository contents

```
.
├── fashionvision/
│   ├── data.py        Loading, official split check, stratified validation split
│   ├── features.py    HOG as a scikit-learn transformer
│   ├── models.py      The eight candidate pipelines
│   ├── evaluate.py    Metrics, bootstrap interval, McNemar test, shifts and noise
│   └── plots.py       Figures
├── run.py             Runs everything and writes results/
├── tests/             12 unit tests on synthetic data (no download needed)
├── data/README.md     Dataset provenance and citation
├── results/           metrics.json, validation.json, figures, failed-refit record
├── docs/              methodology.md, social-preview.png
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/Ibrahim-Al-Jid/fashion-mnist-classical-vision.git
cd fashion-mnist-classical-vision
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                                              # synthetic data, about 2 seconds
python run.py                                          # downloads Fashion-MNIST (about 30 MB) on first run
```

`python run.py` takes about 30 to 40 minutes on one CPU, and needs about 1.5 GB of memory. The slow part is the gradient boosting fit. Selection results are cached in `results/validation.json`, so an interrupted run resumes.

## Limits

* One seed and one validation split. Differences under about a point between the top models are not established.
* Hyperparameters are untuned defaults chosen before looking at results. A tuned model of any family could change the ranking.
* No convolutional network is included, and none is claimed to be worse or better. On this benchmark they are known to score higher than anything here.
* Fashion-MNIST is clean, centred and low resolution. The robustness numbers use synthetic shifts and noise only.
* The final models use 50,000 training images, for the reason given above.

## Data

> Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.

Downloaded from OpenML through scikit-learn. See [`data/README.md`](data/README.md). The MIT licence covers the code in this repository, not the data.

## Licence

MIT, see [LICENSE](LICENSE).
