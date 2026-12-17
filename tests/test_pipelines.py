import pytest
from sklearn.pipeline import Pipeline

from fmnist_dr.pipelines import CLASSIFIER_NAMES, make_pipeline, param_grid


@pytest.mark.parametrize("name", CLASSIFIER_NAMES)
def test_make_pipeline_has_pca_then_classifier(name):
    pipe = make_pipeline(name, seed=0)
    assert isinstance(pipe, Pipeline)
    assert [step for step, _ in pipe.steps] == ["pca", "clf"]


def test_unknown_classifier_raises():
    with pytest.raises(KeyError, match="knn"):
        make_pipeline("knn", seed=0)


def test_param_grid_has_full_feature_entry():
    grid = param_grid("svc", k_grid=[10, 25], n_features=784)
    assert any(entry.get("pca") == ["passthrough"] for entry in grid)
    pca_entry = next(e for e in grid if "pca__n_components" in e)
    assert pca_entry["pca__n_components"] == [10, 25]


def test_param_grid_drops_k_above_feature_count():
    grid = param_grid("gnb", k_grid=[10, 25, 50], n_features=30)
    pca_entry = next(e for e in grid if "pca__n_components" in e)
    assert pca_entry["pca__n_components"] == [10, 25]


def test_param_grid_without_full_feature():
    grid = param_grid("dt", k_grid=[10], n_features=784, include_full=False)
    assert all("passthrough" not in e.get("pca", []) for e in grid)


def test_whiten_option_only_adds_whiten_to_pca_entry():
    grid = param_grid("gnb", k_grid=[10], n_features=784, whiten=True)
    pca_entry = next(e for e in grid if "pca__n_components" in e)
    assert pca_entry["pca__whiten"] == [False, True]
