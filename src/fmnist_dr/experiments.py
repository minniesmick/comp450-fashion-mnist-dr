"""Grid search, timing, evaluation and 2D embedding scores."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, Isomap, LocallyLinearEmbedding
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from fmnist_dr.pipelines import make_pipeline, param_grid


def run_grid_search(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    k_grid: list[int],
    cv: StratifiedKFold,
    n_jobs: int = -1,
    seed: int = 42,
    whiten: bool = False,
    verbose: int = 0,
) -> GridSearchCV:
    """Tune n_components (plus the no-PCA baseline) jointly with the classifier."""
    search = GridSearchCV(
        make_pipeline(name, seed),
        param_grid(name, k_grid, n_features=X.shape[1], whiten=whiten),
        scoring="accuracy",
        cv=cv,
        n_jobs=n_jobs,
        refit=False,
        verbose=verbose,
    )
    return search.fit(X, y)


def accuracy_vs_k(
    search: GridSearchCV, n_features: int, split_by: str | None = None
) -> pd.DataFrame:
    """Best CV accuracy for each k (over the classifier's own hyperparameters).

    The full-feature row has ``k == n_features`` and ``is_full == True``.
    ``split_by`` names one more parameter (e.g. ``"pca__whiten"``) to keep apart
    instead of maximising over it; it becomes a column, missing values become False.
    """
    res = pd.DataFrame(search.cv_results_)
    is_full = res["param_pca"].astype(str).eq("passthrough") if "param_pca" in res else False
    k = res.get("param_pca__n_components", pd.Series(np.nan, index=res.index))
    res["k"] = np.where(is_full, n_features, pd.to_numeric(k, errors="coerce")).astype(int)
    res["is_full"] = is_full
    keys = ["k"]
    if split_by is not None:
        col = f"param_{split_by}"
        values = res[col] if col in res else pd.Series(False, index=res.index)
        res[split_by] = values.where(values.notna(), False).astype(bool)
        keys.append(split_by)
    best = res.loc[res.groupby(keys)["mean_test_score"].idxmax()]
    extra = {split_by: best[split_by].to_numpy()} if split_by is not None else {}
    return pd.DataFrame(
        {
            "k": best["k"].to_numpy(),
            **extra,
            "cv_mean": best["mean_test_score"].to_numpy(),
            "cv_std": best["std_test_score"].to_numpy(),
            "mean_fit_time_cv": best["mean_fit_time"].to_numpy(),
            "is_full": best["is_full"].to_numpy(dtype=bool),
            "params": [_plain(p) for p in best["params"]],
        }
    ).sort_values(keys, ignore_index=True)


def _plain(params: dict) -> dict:
    """Turn NumPy scalars into plain Python values so params print and serialise cleanly."""
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}


def tradeoff_k(curve: pd.DataFrame, tol: float = 0.01) -> int | None:
    """Smallest k whose CV accuracy is within ``tol`` of the full-feature accuracy."""
    full = curve.loc[curve["is_full"], "cv_mean"]
    if full.empty:
        return None
    reduced = curve.loc[~curve["is_full"]].sort_values("k")
    ok = reduced.loc[reduced["cv_mean"] >= full.iloc[0] - tol, "k"]
    return int(ok.iloc[0]) if not ok.empty else None


@dataclass
class TimedFit:
    model: Pipeline
    fit_time: float       # PCA fit + classifier fit, seconds
    predict_time: float   # PCA transform + classifier predict, seconds
    y_pred: np.ndarray


def fit_and_time(
    pipeline: Pipeline, params: dict, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray
) -> TimedFit:
    """Fit a fresh copy of ``pipeline`` with ``params`` and time fit and predict separately."""
    model = clone(pipeline).set_params(**params)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_time = time.perf_counter() - start
    start = time.perf_counter()
    y_pred = model.predict(X_test)
    predict_time = time.perf_counter() - start
    return TimedFit(model, fit_time, predict_time, y_pred)


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> dict:
    """Accuracy, macro F1, per-class F1 and the confusion matrix (JSON-friendly lists)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro")),
        "per_class_f1": f1_score(y_true, y_pred, labels=labels, average=None).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


EMBEDDING_METHODS = ("pca", "isomap", "lle", "tsne", "umap")


def umap_available() -> bool:
    """True when the optional ``umap-learn`` package can be imported."""
    try:
        import umap  # noqa: F401
    except Exception:  # noqa: BLE001 - a broken install (e.g. numba clash) is also "not available"
        return False
    return True


def _umap(n_neighbors: int, seed: int):
    try:
        from umap import UMAP
    except ImportError as e:
        raise ImportError("UMAP needs the optional package: python -m pip install umap-learn") from e
    return UMAP(n_components=2, n_neighbors=n_neighbors, random_state=seed)


def tsne_perplexity(n_neighbors: int, n_samples: int) -> float:
    """t-SNE perplexity: ``n_neighbors``, lowered below ``n_samples`` when the input is tiny."""
    return float(min(n_neighbors, n_samples - 1))


def embed_2d(method: str, X: np.ndarray, n_neighbors: int, seed: int) -> np.ndarray:
    """2D projection with PCA, Isomap, standard LLE, t-SNE or UMAP.

    ``n_neighbors`` sets the neighbourhood size of Isomap, LLE and UMAP and the
    perplexity of t-SNE (see ``tsne_perplexity``).
    """
    perplexity = tsne_perplexity(n_neighbors, len(X))
    factories = {
        "pca": lambda: PCA(n_components=2, random_state=seed),
        "isomap": lambda: Isomap(n_components=2, n_neighbors=n_neighbors),
        "lle": lambda: LocallyLinearEmbedding(
            n_components=2, n_neighbors=n_neighbors, random_state=seed
        ),
        "tsne": lambda: TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=seed),
        "umap": lambda: _umap(n_neighbors, seed),
    }
    return np.asarray(factories[method]().fit_transform(X))


def score_embedding(Z: np.ndarray, y: np.ndarray, seed: int, n_neighbors: int = 5) -> dict:
    """Silhouette score (true labels as clusters) and 5-fold CV k-NN accuracy in 2D."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    knn = cross_val_score(KNeighborsClassifier(n_neighbors=n_neighbors), Z, y, cv=cv)
    return {"silhouette": float(silhouette_score(Z, y)), "knn_accuracy": float(knn.mean())}
