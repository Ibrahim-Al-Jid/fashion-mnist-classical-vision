# Data

**Fashion-MNIST** (Xiao, Rasul and Vollgraf, Zalando Research, 2017). 70,000 grayscale product images, 28 x 28 pixels, 10 classes: 60,000 official training images and 10,000 official test images, exactly balanced (6,000 and 1,000 per class).

The dataset is not committed. `fashionvision.data.load_fashion_mnist()` downloads it from OpenML (dataset name `Fashion-MNIST`) through scikit-learn on first use and caches it in `data/raw/` (git-ignored, about 30 MB).

| Label | Class |
| --- | --- |
| 0 | T-shirt/top |
| 1 | Trouser |
| 2 | Pullover |
| 3 | Dress |
| 4 | Coat |
| 5 | Sandal |
| 6 | Shirt |
| 7 | Sneaker |
| 8 | Bag |
| 9 | Ankle boot |

The OpenML copy lists the official training rows first and the official test rows last. The loader checks this against the class counts and raises an error if the order is different, so the "official test set" claim in the results is verified, not assumed.

> Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.

The dataset is released by Zalando under the MIT licence. The licence in this repository covers the code.
