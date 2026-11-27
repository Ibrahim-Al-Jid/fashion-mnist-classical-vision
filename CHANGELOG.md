# Changelog

**English** | [العربية](CHANGELOG.ar.md)

## 2026-11-27 initial release

- Eight scikit-learn pipelines on Fashion-MNIST: dummy, logistic regression, random forest, histogram gradient boosting, MLP, RBF SVM on PCA, logistic regression on HOG, RBF SVM on HOG + PCA.
- Model selection on a stratified validation split of the training set; the official test set is scored once.
- Selected model: histogram gradient boosting, validation accuracy 0.9035, test accuracy 0.8936 (95% bootstrap interval 0.887 to 0.900).
- Exact McNemar test against the runner-up (p = 0.091, not significant) and against logistic regression (p = 7e-61).
- Robustness to test-time shifts and Gaussian noise, learning curve, per-class report.
- 12 unit tests on synthetic data.
- Bilingual README and CHANGELOG.

### Known issue found during the build

- Refitting the boosted model on all 60,000 training images failed to train (training accuracy 0.894, test accuracy 0.811, reproduced in a second run). Reported models are the validated 50,000-image fits instead. The failed attempt is in `results/refit60k_first_attempt_metrics.json`.
- Two out-of-memory crashes in the first versions of the HOG pipeline were fixed by writing features into a preallocated array and by replacing the linear SVM on HOG features with logistic regression, which needs less memory.
