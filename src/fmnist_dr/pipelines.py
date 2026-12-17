"""PCA + classifier pipelines and their hyperparameter grids."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

CLASSIFIER_NAMES = ("gnb", "dt", "rf", "svc")

# Each classifier's own hyperparameters, tuned jointly with n_components.
# Kept small on purpose: 5-fold CV x 6 values of k multiplies every entry by 30 fits.
CLASSIFIER_GRIDS: dict[str, dict[str, list]] = {
    "gnb": {"clf__var_smoothing": list(np.logspace(-9, -1, 5))},
    "dt": {"clf__max_depth": [10, 20, None], "clf__min_samples_leaf": [1, 5]},
    "rf": {"clf__n_estimators": [100, 300], "clf__max_features": ["sqrt"]},
    "svc": {"clf__C": [1.0, 10.0], "clf__gamma": ["scale"]},
}


def _classifier(name: str, seed: int):
    factories = {
        "gnb": lambda: GaussianNB(),
        "dt": lambda: DecisionTreeClassifier(random_state=seed),
        # n_jobs=1 so that timings are single-core and comparable across classifiers.
        "rf": lambda: RandomForestClassifier(random_state=seed, n_jobs=1),
        "svc": lambda: SVC(kernel="rbf"),
    }
    try:
        return factories[name]()
    except KeyError as e:
        raise KeyError(f"Unknown classifier {name!r}; choose from {CLASSIFIER_NAMES}") from e


def make_pipeline(name: str, seed: int) -> Pipeline:
    """Pipeline(pca -> clf). Set ``pca`` to "passthrough" for the full-feature baseline."""
    return Pipeline([("pca", PCA(random_state=seed)), ("clf", _classifier(name, seed))])


def param_grid(
    name: str,
    k_grid: Iterable[int],
    n_features: int,
    include_full: bool = True,
    whiten: bool = False,
) -> list[dict[str, list]]:
    """Grid for GridSearchCV: one entry with PCA over ``k_grid``, one with no PCA.

    Values of k above ``n_features`` are dropped. ``whiten`` adds PCA whitening as a
    tunable option (only meaningful with PCA, so it is not added to the full entry).
    """
    clf_grid = CLASSIFIER_GRIDS[name]
    ks = [int(k) for k in k_grid if k <= n_features]
    grid: list[dict[str, list]] = []
    if ks:
        pca_entry = {"pca__n_components": ks, **clf_grid}
        if whiten:
            pca_entry["pca__whiten"] = [False, True]
        grid.append(pca_entry)
    if include_full:
        grid.append({"pca": ["passthrough"], **clf_grid})
    return grid
