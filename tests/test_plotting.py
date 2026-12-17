import numpy as np
import pandas as pd

from fmnist_dr import plotting


def test_plots_write_files(tmp_path):
    curve = pd.DataFrame(
        {
            "classifier": ["gnb"] * 3,
            "k": [10, 50, 784],
            "cv_mean": [0.6, 0.7, 0.55],
            "cv_std": [0.01, 0.01, 0.02],
            "test_accuracy": [0.6, 0.7, 0.55],
            "fit_time": [0.1, 0.2, 0.5],
            "predict_time": [0.01, 0.02, 0.05],
            "is_full": [False, False, True],
        }
    )
    plotting.plot_accuracy_vs_k(curve, tmp_path / "acc.png")
    plotting.plot_time_vs_k(curve, tmp_path / "time.png")
    plotting.plot_confusions({"gnb": np.eye(3)}, ["a", "b", "c"], tmp_path / "cm.png")
    plotting.plot_per_class_f1({"gnb": [0.1, 0.5, 0.9]}, ["a", "b", "c"], tmp_path / "f1.png")
    rng = np.random.default_rng(0)
    plotting.plot_embeddings(
        {m: rng.normal(size=(30, 2)) for m in ["pca", "isomap", "lle", "tsne"]},
        np.arange(30) % 3, ["a", "b", "c"], tmp_path / "emb.png"
    )
    assert len(list(tmp_path.glob("*.png"))) == 5
