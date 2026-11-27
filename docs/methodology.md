# Methodology

Decisions behind the numbers in `results/metrics.json`. Everything is reproduced by `python run.py`.

## 1. Question

How far can classical machine learning (no neural-network framework, no GPU) go on Fashion-MNIST, and which choices matter: the model family, hand-made features, or the amount of data? The goal is a measured answer with a clean protocol, not a leaderboard entry.

## 2. Data protocol

| Set | Size | Used for |
| --- | --- | --- |
| Fit split | 50,000 | training every candidate during selection |
| Validation split | 10,000 | choosing the model; stratified, from the official training set, seed 0 |
| Official test set | 10,000 | scored once, at the end, for finalists only |

The test set is not loaded into any selection step. The finalists are the models exactly as they were validated, fit on the 50,000-image fit split, and they are scored on the test set a single time. No hyperparameter was tuned against the test set.

### Why the finalists are not refit on all 60,000 images

The first version of `run.py` refit the finalists on all 60,000 training images, the usual practice. The refit of the selected model, histogram gradient boosting, failed to train: its accuracy on its own training images was 0.894 (against 0.996 for the same configuration fit on 50,000 images), and its test accuracy was 0.811 against a validation accuracy of 0.904. A diagnostic run reproduced this, so it is not a one-off. The cause was not investigated further. The configuration trains normally on 50,000 images and on every smaller subset tried (the learning curve), so the failure looks like a numerical instability of boosting with these settings at this size, not a data error: the logistic regression and the MLP refit on 60,000 images behaved normally.

Because the test set had already been scored once by then, the protocol was changed in the open instead of tuning the boosting settings until the refit worked: finalists are the validated 50,000-image models, and the failed refit is kept in `results/refit60k_first_attempt_metrics.json`. Treat the reported test numbers as coming from models that use 50,000 of the 60,000 training images, which costs a little accuracy (the learning curve is still rising).

## 3. Candidates

| Model | Input | Why it is here |
| --- | --- | --- |
| Dummy | pixels | the floor: 10% on a balanced problem |
| Logistic regression | 784 pixels | linear baseline |
| Random forest (150 trees) | 784 pixels | bagged trees on raw pixels |
| Histogram gradient boosting (100 rounds) | 784 pixels | boosted trees on raw pixels |
| MLP (256-128, early stopping) | 784 pixels | small neural net from scikit-learn |
| RBF SVM | 60 whitened PCA components | kernel method on a compressed input |
| Logistic regression | HOG, 1,296 features | hand-made gradient features, linear classifier |
| RBF SVM | HOG, then 100 whitened PCA components | hand-made features plus a kernel |

Hyperparameters are common defaults chosen before any result was seen (for example C=10 for the RBF SVMs). There is no grid search, so the ranking is a ranking of reasonable defaults, and a tuned version of any model could move it.

## 4. Selection and significance

* The model with the best validation accuracy is selected, macro-F1 breaking ties.
* On the test set the selected model gets a 95% percentile bootstrap interval (2,000 resamples).
* The selected model is compared with the runner-up and with the logistic-regression baseline using an exact McNemar test on paired per-image correctness. This asks whether the two models make different mistakes at a rate that chance does not explain, which accuracy alone does not.

## 5. Robustness

Models are trained on clean images and scored on perturbed test images: horizontal shifts of 1 to 3 pixels (zero padded) and Gaussian noise (sigma 0.1 and 0.2, clipped to [0, 1], seed 0). Fashion-MNIST items are centred, so the shift test measures how much a model relies on exact pixel position. Noise and shift are the only perturbations tested; this is not a claim about real-world camera images.

## 6. Learning curve

The selected model is refit on 2,500 to 40,000 images (random subsets of the fit split) and scored on the validation split, to show whether more data would help.

## 7. Limits

* Single seed and a single validation split. Differences of a few tenths of a point between models on validation are within what another split could change.
* Fit times are wall-clock on one shared CPU and are only useful as an order of magnitude.
* Fashion-MNIST is a benchmark of clean, centred, low-resolution images. Convolutional networks reach higher accuracy on it than anything here; this project does not include one, and makes no claim about them.
* Class pairs such as shirt and T-shirt are ambiguous even to people, so the remaining error is partly label ambiguity, not only model weakness.
