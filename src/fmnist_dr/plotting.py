"""Figures for Iteration 3. Every function writes one PNG and closes the figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fmnist_dr.config import CLASSIFIER_LABELS  # noqa: E402


_METHOD_LABELS = {"pca": "PCA", "isomap": "Isomap", "lle": "LLE", "tsne": "t-SNE", "umap": "UMAP"}


def _label(name: str) -> str:
    return CLASSIFIER_LABELS.get(name, name)


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _k_axis(ax, ks) -> None:
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Number of PCA components k (784 = no PCA)")


def plot_accuracy_vs_k(curve: pd.DataFrame, path: Path) -> None:
    """CV accuracy (with ±1 std band) and test accuracy against k, one line per classifier."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, g in curve.groupby("classifier", sort=False):
        g = g.sort_values("k")
        line, = ax.plot(g["k"], g["cv_mean"], marker="o", label=f"{_label(name)} (CV)")
        ax.fill_between(g["k"], g["cv_mean"] - g["cv_std"], g["cv_mean"] + g["cv_std"],
                        color=line.get_color(), alpha=0.15)
        if "test_accuracy" in g:
            ax.plot(g["k"], g["test_accuracy"], ls="--", marker="x", color=line.get_color(),
                    label=f"{_label(name)} (test)")
    _k_axis(ax, sorted(curve["k"].unique()))
    ax.set_ylabel("Accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    _save(fig, path)


def plot_time_vs_k(curve: pd.DataFrame, path: Path) -> None:
    """Fit (PCA + training) and prediction time against k, log scale."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for col, ax, title in [("fit_time", axes[0], "PCA + training time"),
                           ("predict_time", axes[1], "Prediction time (test set)")]:
        for name, g in curve.groupby("classifier", sort=False):
            g = g.sort_values("k")
            ax.plot(g["k"], g[col], marker="o", label=_label(name))
        _k_axis(ax, sorted(curve["k"].unique()))
        ax.set_yscale("log")
        ax.set_ylabel("Seconds")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    _save(fig, path)


def plot_confusions(confusions: dict[str, np.ndarray], class_names: list[str], path: Path) -> None:
    """Row-normalised confusion matrices, one panel per classifier."""
    n = len(confusions)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.2), squeeze=False)
    for ax, (name, cm) in zip(axes[0], confusions.items()):
        cm = np.asarray(cm, dtype=float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(_label(name), fontsize=9)
        ticks = range(len(class_names))
        ax.set_xticks(ticks)
        ax.set_xticklabels(class_names, rotation=90, fontsize=6)
        ax.set_yticks(ticks)
        ax.set_yticklabels(class_names, fontsize=6)
        ax.set_xlabel("Predicted", fontsize=8)
        for i in ticks:
            for j in ticks:
                if norm[i, j] >= 0.05:
                    ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=5,
                            color="white" if norm[i, j] > 0.5 else "black")
    axes[0][0].set_ylabel("True", fontsize=8)
    _save(fig, path)


def plot_per_class_f1(f1s: dict[str, list[float]], class_names: list[str], path: Path) -> None:
    """Grouped bars of per-class F1, one group per class."""
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.8 / max(len(f1s), 1)
    x = np.arange(len(class_names))
    for i, (name, vals) in enumerate(f1s.items()):
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=_label(name))
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("F1 (test set)")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8, ncol=len(f1s))
    _save(fig, path)


def plot_embeddings(
    embeddings: dict[str, np.ndarray], y: np.ndarray, class_names: list[str], path: Path,
    scores: dict[str, dict] | None = None,
) -> None:
    """Scatter of each 2D projection, coloured by class."""
    n = len(embeddings)
    ncols = min(n, 3)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.6 * nrows), squeeze=False)
    cmap = plt.get_cmap("tab10")
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.set_visible(False)
    for ax, (method, Z) in zip(flat, embeddings.items()):
        for c, cname in enumerate(class_names):
            m = y == c
            ax.scatter(Z[m, 0], Z[m, 1], s=3, alpha=0.6, color=cmap(c), label=cname)
        title = _METHOD_LABELS.get(method, method)
        if scores and method in scores:
            s = scores[method]
            title += f"\nsilhouette {s['silhouette']:.3f}, k-NN acc {s['knn_accuracy']:.3f}"
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    flat[ncols - 1].legend(markerscale=4, fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    _save(fig, path)
