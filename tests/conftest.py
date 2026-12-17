"""Shared fixtures: small synthetic data shaped like flattened images."""

import numpy as np
import pytest
from sklearn.datasets import make_classification


@pytest.fixture
def toy_data() -> tuple[np.ndarray, np.ndarray]:
    """600 samples, 40 features in [0, 1], 3 balanced classes."""
    X, y = make_classification(
        n_samples=600,
        n_features=40,
        n_informative=10,
        n_classes=3,
        n_clusters_per_class=1,
        random_state=0,
    )
    X = (X - X.min()) / (X.max() - X.min())
    return X.astype(np.float32), y
