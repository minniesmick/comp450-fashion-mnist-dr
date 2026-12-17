# The Effect of Dimensionality Reduction on Classifier Performance: A Case Study on the Fashion-MNIST Dataset

AI205 / COMP450 Artificial Intelligence term project, Fall 2026-27.

## Research question

How does Principal Component Analysis (PCA) affect the accuracy and training time of four classic classifiers on Fashion-MNIST?

- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- Support Vector Classification (SVC)

Supporting question: do the nonlinear methods Isomap and LLE separate the clothing classes better than PCA in two dimensions?

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Xiao, Rasul & Vollgraf, 2017): 70,000 grayscale 28 × 28 images of Zalando products in 10 balanced classes, with the official 60,000 / 10,000 train/test split. It is loaded with `sklearn.datasets.fetch_openml("Fashion-MNIST")`, so no data files are stored in this repository. Pixels are min–max scaled to [0, 1].

## Repository layout

```
notebooks/
  COMP450_Iteration2_EDA.ipynb   # Iteration 2: descriptive statistics and figures
requirements.txt
```

## Iteration 2: literature review and EDA (done)

The Iteration 2 report reviews sixteen sources (the dataset, PCA, Isomap, LLE, earlier studies of dimensionality reduction before classification, the four classifiers and the evaluation methods) and presents an exploratory analysis of the full dataset. The notebook reproduces every table and figure in the EDA section. Main findings:

- The data need no cleaning or rebalancing: no missing values, no duplicates and exactly balanced classes.
- The data are highly redundant: about half of all pixel values are zero, about 12% of pixels are near-constant and neighbouring pixels are strongly correlated.
- PCA keeps 95% of the variance with 188 components; the planned grid of 10–150 components covers about 72–94%.
- The hardest classes are expected to be the upper-body garments (Shirt, T-shirt/top, Pullover, Coat).
- Train and test statistics agree, so there is no distribution shift between the splits.

## Iteration 3: planned experiments

- Build `Pipeline(PCA → classifier)` for each of the four classifiers.
- Tune the number of components together with each classifier's own hyperparameters using `GridSearchCV` with 5-fold stratified cross-validation, on a stratified 10,000-image training subset.
- Grid over `n_components` = 10, 25, 50, 100, 150 (plus the full 784-pixel baseline).
- Refit each best model and measure PCA-plus-training time and prediction time separately from grid-search time.
- Compute 2D PCA, Isomap and LLE projections on a stratified 5,000-image subset and compare them with the silhouette score and k-NN accuracy.
- Compare the results with the reference values from the literature.

## Running

```bash
python -m pip install -r requirements.txt
jupyter notebook notebooks/COMP450_Iteration2_EDA.ipynb
```

The notebook was written for Google Colab and also runs locally. Figures are saved to `fig/`, which is not tracked.
