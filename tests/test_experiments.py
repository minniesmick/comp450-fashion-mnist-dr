import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from fmnist_dr.experiments import (
    accuracy_vs_k,
    embed_2d,
    evaluate,
    fit_and_time,
    run_grid_search,
    score_embedding,
    tradeoff_k,
    tsne_perplexity,
)
from fmnist_dr.pipelines import make_pipeline


@pytest.fixture
def gnb_search(toy_data):
    X, y = toy_data
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    return run_grid_search("gnb", X, y, k_grid=[2, 5, 10], cv=cv, n_jobs=1, seed=0)


def test_accuracy_vs_k_has_one_row_per_k_including_full(gnb_search, toy_data):
    curve = accuracy_vs_k(gnb_search, n_features=toy_data[0].shape[1])
    assert curve["k"].tolist() == [2, 5, 10, 40]
    assert curve["cv_mean"].between(0, 1).all()
    assert curve["is_full"].tolist() == [False, False, False, True]


def test_accuracy_vs_k_params_are_plain_python(gnb_search, toy_data):
    curve = accuracy_vs_k(gnb_search, n_features=toy_data[0].shape[1])
    smoothing = curve["params"].iloc[0]["clf__var_smoothing"]
    assert type(smoothing) is float


def test_accuracy_vs_k_split_by_whiten(toy_data):
    X, y = toy_data
    cv = StratifiedKFold(3, shuffle=True, random_state=0)
    search = run_grid_search("gnb", X, y, k_grid=[2, 5], cv=cv, n_jobs=1, seed=0, whiten=True)
    curve = accuracy_vs_k(search, n_features=X.shape[1], split_by="pca__whiten")
    assert list(zip(curve["k"], curve["pca__whiten"])) == [
        (2, False), (2, True), (5, False), (5, True), (40, False)
    ]


def _curve(rows):
    return pd.DataFrame(rows, columns=["k", "cv_mean", "is_full"])


@pytest.mark.parametrize(
    "rows, expected",
    [
        ([(10, 0.80, False), (50, 0.885, False), (100, 0.89, False), (784, 0.89, True)], 50),
        ([(10, 0.95, False), (784, 0.90, True)], 10),
        ([(10, 0.50, False), (50, 0.60, False), (784, 0.90, True)], None),
        ([(10, 0.50, False)], None),
    ],
    ids=["within-1pp", "pca-beats-full", "none-close", "no-full-row"],
)
def test_tradeoff_k(rows, expected):
    assert tradeoff_k(_curve(rows), tol=0.01) == expected


def test_fit_and_time_returns_positive_times(toy_data):
    X, y = toy_data
    timed = fit_and_time(make_pipeline("gnb", seed=0), {"pca__n_components": 5}, X, y, X)
    assert timed.fit_time > 0 and timed.predict_time > 0
    assert timed.y_pred.shape == y.shape


def test_evaluate_keys_and_shapes():
    y_true = np.array([0, 0, 1, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 1, 2, 0])
    metrics = evaluate(y_true, y_pred, labels=[0, 1, 2])
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    assert len(metrics["per_class_f1"]) == 3
    assert np.array(metrics["confusion"]).shape == (3, 3)


@pytest.mark.parametrize("method", ["pca", "isomap", "lle", "tsne"])
def test_embed_2d_shape(method, toy_data):
    X, _ = toy_data
    Z = embed_2d(method, X[:200], n_neighbors=15, seed=0)
    assert Z.shape == (200, 2)
    assert np.isfinite(Z).all()


@pytest.mark.slow
def test_embed_2d_umap_shape(toy_data):
    pytest.importorskip("umap")
    Z = embed_2d("umap", toy_data[0][:200], n_neighbors=15, seed=0)
    assert Z.shape == (200, 2)


def test_tsne_perplexity_is_capped_for_small_inputs(toy_data):
    Z = embed_2d("tsne", toy_data[0][:40], n_neighbors=50, seed=0)
    assert Z.shape == (40, 2)


@pytest.mark.parametrize("n_samples, expected", [(5000, 50.0), (40, 39.0)])
def test_tsne_perplexity(n_samples, expected):
    assert tsne_perplexity(50, n_samples) == expected


def test_embed_2d_unknown_method_raises(toy_data):
    with pytest.raises(KeyError):
        embed_2d("lda", toy_data[0], n_neighbors=10, seed=0)


def test_score_embedding_ranges(toy_data):
    X, y = toy_data
    scores = score_embedding(X[:, :2], y, seed=0)
    assert -1 <= scores["silhouette"] <= 1
    assert 0 <= scores["knn_accuracy"] <= 1
