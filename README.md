<a id="top"></a>

# The Effect of Dimensionality Reduction on Classifier Performance: A Case Study on the Fashion-MNIST Dataset

AI205 / COMP450 Artificial Intelligence term project, Fall 2026-27.

## Contents

- [Research question](#research-question)
- [Dataset](#dataset)
- [Quick start](#quick-start)
- [Iteration 2: literature review and EDA (done)](#iteration-2-literature-review-and-eda-done)
- [Iteration 3: PCA before classification](#iteration-3-pca-before-classification)
- [Iteration 3 results](#iteration-3-results)
- [Iteration 3: training on all 60,000 images](#iteration-3-training-on-all-60000-images)
- [Outputs](#outputs)
- [Development](#development)
- [Project structure](#project-structure)
- [Roadmap](#roadmap)

## Research question

How does Principal Component Analysis (PCA) affect the accuracy and training time of four classic classifiers on Fashion-MNIST?

- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- Support Vector Classification (SVC)

Supporting question: do the nonlinear methods Isomap and LLE separate the clothing classes better than PCA in two dimensions? (t-SNE and UMAP are added as reference points.)

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist) (Xiao, Rasul & Vollgraf, 2017): 70,000 grayscale 28 × 28 images of Zalando products in 10 balanced classes, with the official 60,000 / 10,000 train/test split. No data files are stored in this repository. The code loads the data in one of two ways:

- from OpenML with `sklearn.datasets.fetch_openml("Fashion-MNIST")` (default, same as the Iteration 2 notebook), or
- from a local folder holding the four official files (`train-images-idx3-ubyte.gz`, `train-labels-idx1-ubyte.gz`, `t10k-images-idx3-ubyte.gz`, `t10k-labels-idx1-ubyte.gz`) with `--data-dir`, for machines that cannot reach OpenML.

Both give the same 60,000 / 10,000 split. Pixels are min–max scaled to [0, 1].

## Quick start

1. Clone the repository and install the dependencies (Python 3.10 or newer):

   ```bash
   git clone https://github.com/minniesmick/comp450-fashion-mnist-dr.git
   cd comp450-fashion-mnist-dr
   python -m pip install -r requirements.txt
   ```

2. Check that everything works with the quick run (about 30 seconds; small subsets and grid, outputs go to `results/quick/` and `fig/quick/`, which are not tracked):

   ```bash
   python scripts/run_iteration3.py --quick
   ```

3. Run the full Iteration 3 experiment (about 6–7 minutes on a 4-core laptop CPU):

   ```bash
   python scripts/run_iteration3.py
   ```

   On Google Colab, run the same commands in a cell with a leading `!` after `%cd comp450-fashion-mnist-dr`.

Useful options:

| Option | Effect |
|---|---|
| `--data-dir PATH` | read the official `.gz` files from `PATH` instead of OpenML |
| `--quick` | smoke test: 200 images/class, k = 10 and 50, 3 folds |
| `--refit-on full` | train the final models on all 60,000 training images instead of the 10,000-image subset (slower, closer to the literature setting) |
| `--whiten-gnb` | also tune PCA whitening for Gaussian NB (for the per-k comparison use `scripts/compare_gnb_whitening.py`) |
| `--classifiers gnb svc` | run only some classifiers |
| `--skip-embeddings` | skip the 2D projections |
| `--only-embeddings` | run only the 2D projections; methods not rerun keep their earlier rows in `embeddings.csv` |
| `--embed-methods pca tsne ...` | choose 2D methods from `pca isomap lle tsne umap` (default: all, UMAP only if installed) |
| `--n-jobs N` | parallel cross-validation fits (default: all cores) |

UMAP is optional: `python -m pip install umap-learn`. Without it the run skips UMAP with a warning. Its first run in a new environment takes about a minute longer while numba compiles.

The Iteration 2 notebook still runs on its own:

```bash
jupyter notebook notebooks/COMP450_Iteration2_EDA.ipynb
```

## Iteration 2: literature review and EDA (done)

The Iteration 2 report reviews sixteen sources (the dataset, PCA, Isomap, LLE, earlier studies of dimensionality reduction before classification, the four classifiers and the evaluation methods) and presents an exploratory analysis of the full dataset. The notebook reproduces every table and figure in the EDA section. Main findings:

- The data need no cleaning or rebalancing: no missing values, no duplicates and exactly balanced classes.
- The data are highly redundant: about half of all pixel values are zero, about 12% of pixels are near-constant and neighbouring pixels are strongly correlated.
- PCA keeps 95% of the variance with 188 components; the planned grid of 10–150 components covers about 72–94%.
- The hardest classes are expected to be the upper-body garments (Shirt, T-shirt/top, Pullover, Coat).
- Train and test statistics agree, so there is no distribution shift between the splits.

## Iteration 3: PCA before classification

The design follows the plan in the Iteration 2 report (`docs/plans/2026-12-17-iteration3.md` has the implementation plan).

- **Pipelines.** `Pipeline(PCA → classifier)` for each classifier. The full-feature baseline is the same pipeline with the PCA step set to `passthrough`, so both are tuned in one grid search.
- **Tuning.** `GridSearchCV` with 5-fold `StratifiedKFold` (shuffled, seed 42) and accuracy, on a stratified 10,000-image training subset (1,000 per class). `n_components` ∈ {10, 25, 50, 100, 150} plus the 784-pixel baseline, tuned jointly with each classifier's own hyperparameters:

  | Classifier | Grid |
  |---|---|
  | Gaussian NB | `var_smoothing` ∈ {1e-9, 1e-7, 1e-5, 1e-3, 1e-1} |
  | Decision Tree | `max_depth` ∈ {10, 20, None}, `min_samples_leaf` ∈ {1, 5} |
  | Random Forest | `n_estimators` ∈ {100, 300}, `max_features` = sqrt |
  | SVC | RBF kernel, `C` ∈ {1, 10}, `gamma` = scale |

- **Accuracy-vs-k curve.** For each k the best CV accuracy over the classifier's own hyperparameters is kept. That configuration is then refit on the 10,000-image subset and evaluated once on the official 10,000-image test set.
- **Timing.** PCA fit plus classifier training and test-set prediction are timed separately for every refit, outside the grid search. All models use one CPU core so the times are comparable.
- **Best model per classifier.** The k with the highest CV accuracy (never the test score). For it the script saves test accuracy, macro F1, per-class F1 and the confusion matrix.
- **Trade-off point.** The smallest k whose CV accuracy is within 1 percentage point of the full-feature CV accuracy (or none, if no k gets that close).
- **2D projections.** PCA, Isomap and LLE (`n_neighbors=50`) on a stratified 5,000-image training subset (500 per class), scored with the silhouette score (true classes as clusters) and 5-fold k-NN accuracy (k = 5) in the 2D space. t-SNE (perplexity 50, PCA initialisation) and UMAP (`n_neighbors=50`) run on the same subset as reference points.
- **Literature.** The best test accuracies are compared with the scikit-learn benchmark of Xiao et al. (2017): SVC 89.7%, RF 87.3%, DT 79.8%, GNB 51.1%.

## Iteration 3 results

Full run with the settings above (seed 42, scikit-learn 1.10, 4-core CPU, 6.3 minutes). The numbers are in `results/`; the figures below are copies of `fig/`.

**Accuracy against k** (CV mean on the 10k subset / test accuracy after refit):

| k | Gaussian NB | Decision Tree | Random Forest | SVC |
|---|---|---|---|---|
| 10 | 70.9 / 69.7 | 72.5 / 72.3 | 79.9 / 80.1 | 81.6 / 81.5 |
| 25 | 75.8 / 74.5 | 74.0 / 74.0 | 84.0 / 83.3 | 86.1 / 85.6 |
| 50 | **77.7 / 76.2** | 73.9 / 73.3 | 84.4 / 83.6 | 87.0 / 86.5 |
| 100 | 76.6 / 75.7 | 73.1 / 72.8 | 84.6 / 83.7 | 87.6 / 86.8 |
| 150 | 75.1 / 74.7 | 72.8 / 73.2 | 84.3 / 83.6 | **87.6 / 87.0** |
| 784 (no PCA) | 67.7 / 67.2 | **77.3 / 77.0** | **85.9 / 85.1** | 87.5 / 87.0 |

![Accuracy against k](docs/img/accuracy_vs_k.png)

**Best model per classifier** (selected by CV accuracy, evaluated on the test set):

| Classifier | Best k | Test accuracy | Macro F1 | Trade-off k (within 1 pp of no PCA) | Xiao et al. (2017) |
|---|---|---|---|---|---|
| Gaussian NB | 50 | 76.2% | 0.764 | 10 (PCA is better at every k) | 51.1% |
| Decision Tree | 784 | 77.0% | 0.770 | none | 79.8% |
| Random Forest | 784 | 85.1% | 0.849 | none | 87.3% |
| SVC | 150 | 87.0% | 0.870 | 50 | 89.7% |

Main observations:

- **PCA helps Gaussian NB the most.** With PCA the features are decorrelated, which fits the naive independence assumption better: test accuracy rises from 67.2% (raw pixels) to 76.2% at k = 50. Our raw-pixel GNB is already far above the 51.1% in the literature because `var_smoothing` is tuned (the best value, 0.1, smooths the many near-constant pixels).
- **PCA does not help the tree models.** Decision Tree and Random Forest are best on raw pixels, and no k comes within 1 percentage point. Axis-aligned splits seem to use individual pixels well, and PCA mixes them.
- **SVC keeps its accuracy with far fewer features.** At k = 50 the CV accuracy is 0.6 points below the full model, while training is about 9× faster (0.7 s against 6.3 s) and prediction about 8× faster (1.9 s against 16.6 s on 10,000 test images).
- **With 10,000 training images our accuracies are 2–3 points below the literature** for DT, RF and SVC. Training on all 60,000 images closes the gap ([next section](#iteration-3-training-on-all-60000-images)).
- **Shirt is the hardest class** for every classifier (test F1 0.48–0.66), confused mostly with T-shirt/top, Pullover and Coat, as the EDA predicted.

![Training and prediction time against k](docs/img/time_vs_k.png)

![Confusion matrices of the best models](docs/img/confusion_best.png)

![Per-class F1 of the best models](docs/img/per_class_f1_best.png)

**2D projections** (5,000 training images):

| Method | Silhouette | 5-NN accuracy in 2D | Time |
|---|---|---|---|
| PCA | −0.034 | 50.8% | 0.1 s |
| Isomap | 0.021 | 54.5% | 11.6 s |
| LLE | 0.027 | 60.2% | 4.4 s |
| t-SNE | 0.184 | 79.1% | 10.8 s |
| UMAP | 0.199 | 72.4% | 11.8 s |

- **Isomap and LLE separate the classes somewhat better than PCA**, LLE most of all, but their silhouette scores stay near zero.
- **t-SNE and UMAP separate them far better.** t-SNE gives the best k-NN accuracy (79.1%), UMAP the best silhouette (0.199). Both put Trouser, Bag and the footwear classes into their own clusters, while Shirt, T-shirt/top, Pullover and Coat still overlap.
- t-SNE and UMAP are only for visualisation here: they have no `transform` for new images, so they cannot replace PCA in front of a classifier.

![2D projections](docs/img/embeddings_2d.png)

**PCA whitening for Gaussian NB** (`scripts/compare_gnb_whitening.py`, same subset, folds and grid; test accuracy after refit on 10,000 images):

| k | No whitening | Whitening |
|---|---|---|
| 10 | 69.72% | 69.72% |
| 25 | 74.50% | 74.48% |
| 50 | 76.20% | 76.14% |
| 100 | 75.74% | 75.76% |
| 150 | 74.68% | 74.67% |

Whitening makes no real difference (at most 0.06 points), as expected: Gaussian NB fits a separate variance for each feature, so rescaling the features one by one, which is what whitening does, leaves its decisions unchanged. The tiny differences come only from `var_smoothing`, which is relative to the largest feature variance and so acts on a different scale after whitening.

## Iteration 3: training on all 60,000 images

Same run with `--refit-on full`: the grid search (and so the hyperparameters and the CV accuracies) is the same as above, but each final model is trained on all 60,000 training images before the test evaluation. This is the setting of Xiao et al. (2017). Full run: 26 minutes on the same 4-core CPU. The tables are in `results/full60k/`.

**Test accuracy against k, 10k vs 60k training images:**

| k | Gaussian NB | Decision Tree | Random Forest | SVC |
|---|---|---|---|---|
| 10 | 69.7 → 70.1 | 72.3 → 75.9 | 80.1 → 82.5 | 81.5 → 83.3 |
| 25 | 74.5 → 75.1 | 74.0 → 78.1 | 83.3 → 85.7 | 85.6 → 87.7 |
| 50 | 76.2 → **76.8** | 73.3 → 78.2 | 83.6 → 86.4 | 86.5 → 89.1 |
| 100 | 75.7 → 75.9 | 72.8 → 77.8 | 83.7 → 86.5 | 86.8 → 90.0 |
| 150 | 74.7 → 74.7 | 73.2 → 77.6 | 83.6 → 86.4 | 87.0 → **90.0** |
| 784 (no PCA) | 67.2 → 67.2 | 77.0 → **80.1** | 85.1 → **87.8** | 87.0 → 90.0 |

**Best models trained on 60,000 images against the literature:**

| Classifier | Best k | Test accuracy (10k → 60k) | Macro F1 | Xiao et al. (2017) | Difference |
|---|---|---|---|---|---|
| Gaussian NB | 50 | 76.2% → 76.8% | 0.769 | 51.1% | +25.7 pp |
| Decision Tree | 784 | 77.0% → 80.1% | 0.801 | 79.8% | +0.3 pp |
| Random Forest | 784 | 85.1% → 87.8% | 0.876 | 87.3% | +0.5 pp |
| SVC | 150 | 87.0% → 90.0% | 0.900 | 89.7% | +0.3 pp |

- **With all 60,000 images every model matches or slightly beats the literature.** The 2–3 point gap above came from the smaller training set, not from the pipeline.
- **The PCA findings do not change.** PCA still helps Gaussian NB most (67.2% → 76.8%), the tree models are still best on raw pixels, and SVC is still flat from k = 100 on (90.0% at k = 100, 150 and 784).
- **The time savings for SVC grow with the data.** At k = 50 SVC reaches 89.1% (0.9 points below no PCA) and trains 7× faster (29 s against 207 s) and predicts 15× faster (10 s against 146 s on 10,000 test images).
- **Gaussian NB gains almost nothing from more data** (+0.6 points), while the tree models and SVC gain about 3 points.
- **Shirt stays the hardest class** (test F1 0.48–0.73).

![Accuracy against k, models trained on 60,000 images](docs/img/accuracy_vs_k_60k.png)

![Training and prediction time against k, models trained on 60,000 images](docs/img/time_vs_k_60k.png)

## Outputs

`results/` (tracked):

| File | Contents |
|---|---|
| `accuracy_vs_k.csv` | one row per classifier and k: CV mean/std, test accuracy, macro F1, fit and predict time, best hyperparameters |
| `best_models.json` | best model per classifier: parameters, test metrics, per-class F1, confusion matrix, trade-off k |
| `tradeoff.csv` | full-feature vs trade-off k: accuracies, fit times, speed-up |
| `literature_comparison.csv` | best test accuracy against Xiao et al. (2017) |
| `embeddings.csv` | silhouette, k-NN accuracy, time and setting of each 2D projection |
| `embeddings_run_info.json` | settings and versions of the last `--only-embeddings` run |
| `gnb_whitening.csv` | Gaussian NB with and without whitening, per k |
| `cv_results_<clf>.csv` | raw `GridSearchCV.cv_results_` for each classifier |
| `run_info.json` | settings, library versions and run time |
| `full60k/` | the same tables for the run with `--refit-on full` (no 2D projections, which do not depend on the training size) |

`fig/` (not tracked): `accuracy_vs_k.png`, `time_vs_k.png`, `confusion_best.png`, `per_class_f1_best.png`, `embeddings_2d.png`.

## Development

Run the tests (synthetic data only, a few seconds):

```bash
python -m pip install pytest
python -m pytest
```

To install the package itself instead of running the script from the repository root: `python -m pip install -e ".[dev,umap]"`.

- Every random step uses the seed in `src/fmnist_dr/config.py` (42), so a rerun gives the same subsets and splits. Timings depend on the machine.
- A new classifier needs an entry in `_classifier` and `CLASSIFIER_GRIDS` in `src/fmnist_dr/pipelines.py` and a label in `config.CLASSIFIER_LABELS`.
- A new 2D method needs an entry in `EMBEDDING_METHODS` and `embed_2d` in `src/fmnist_dr/experiments.py` and a label in `_METHOD_LABELS` in `plotting.py`.

## Project structure

```
src/fmnist_dr/
  config.py          # seed, class names, k grid, subset sizes, literature accuracies
  data.py            # OpenML or local IDX loading, stratified subsets
  pipelines.py       # PCA + classifier pipelines and hyperparameter grids
  experiments.py     # grid search, accuracy-vs-k, trade-off k, timing, metrics, 2D embeddings
  plotting.py        # Iteration 3 figures
scripts/
  run_iteration3.py  # runs the whole Iteration 3 experiment
  compare_gnb_whitening.py  # Gaussian NB with and without PCA whitening
tests/               # pytest tests on synthetic data
notebooks/
  COMP450_Iteration2_EDA.ipynb   # Iteration 2: descriptive statistics and figures
results/             # Iteration 3 tables (CSV / JSON)
docs/
  plans/             # implementation plan for Iteration 3
  img/               # figures used in this README
pyproject.toml
requirements.txt
```

## Roadmap

- [x] Iteration 2: literature review and EDA
- [x] Iteration 3: PCA + classifier pipelines, grid search, timing, test evaluation
- [x] Iteration 3: 2D PCA, Isomap and LLE projections with silhouette and k-NN scores
- [x] Repeat the final refit on all 60,000 training images (`--refit-on full`)
- [x] PCA whitening for Gaussian NB (no effect, see results)
- [x] t-SNE / UMAP as extra 2D baselines
- [ ] Final report: discussion of the accuracy/time trade-off and the per-class errors

<div align="center">
  <a href="#top">↑ back to top</a>
</div>
