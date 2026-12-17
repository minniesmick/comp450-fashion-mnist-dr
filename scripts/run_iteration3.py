"""Iteration 3: PCA + classifier experiments and 2D projections on Fashion-MNIST.

Usage (from the repository root):
    python scripts/run_iteration3.py                  # full run, data from OpenML
    python scripts/run_iteration3.py --data-dir data/fashion   # official .gz files
    python scripts/run_iteration3.py --quick          # small smoke run (about a minute)
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmnist_dr import config as C  # noqa: E402
from fmnist_dr import plotting  # noqa: E402
from fmnist_dr.data import load_fashion_mnist, stratified_subset  # noqa: E402
from fmnist_dr.experiments import (  # noqa: E402
    accuracy_vs_k,
    embed_2d,
    evaluate,
    fit_and_time,
    run_grid_search,
    score_embedding,
    tradeoff_k,
)
from fmnist_dr.pipelines import CLASSIFIER_NAMES, make_pipeline  # noqa: E402

log = logging.getLogger("iteration3")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, help="folder with the four official *-ubyte.gz files")
    p.add_argument("--quick", action="store_true", help="small subsets and grid, for a smoke test")
    p.add_argument("--classifiers", nargs="+", default=list(CLASSIFIER_NAMES), choices=CLASSIFIER_NAMES)
    p.add_argument("--refit-on", choices=["subset", "full"], default="subset",
                   help="train final models on the 10k tuning subset (default) or all 60k images")
    p.add_argument("--whiten-gnb", action="store_true", help="also try PCA whitening for Gaussian NB")
    p.add_argument("--skip-embeddings", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1, help="parallel CV fits (models themselves use 1 core)")
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--out", type=Path, help="results folder (default results/ or results/quick/)")
    p.add_argument("--fig", type=Path, help="figure folder (default fig/ or fig/quick/)")
    return p.parse_args(argv)


def settings(args: argparse.Namespace) -> dict:
    if args.quick:
        return {"train_per_class": 200, "k_grid": [10, 50], "folds": 3, "embed_per_class": 100}
    return {"train_per_class": C.TRAIN_PER_CLASS, "k_grid": C.K_GRID, "folds": C.CV_FOLDS,
            "embed_per_class": C.EMBED_PER_CLASS}


def run_classifiers(args, s, X_tune, y_tune, X_fit, y_fit, X_test, y_test, out: Path):
    labels = list(range(len(C.CLASS_NAMES)))
    cv = StratifiedKFold(s["folds"], shuffle=True, random_state=args.seed)
    curves, best_models = [], {}
    for name in args.classifiers:
        t0 = time.perf_counter()
        search = run_grid_search(name, X_tune, y_tune, s["k_grid"], cv, n_jobs=args.n_jobs,
                                 seed=args.seed, whiten=(name == "gnb" and args.whiten_gnb))
        grid_time = time.perf_counter() - t0
        pd.DataFrame(search.cv_results_).drop(columns=["params"]).to_csv(
            out / f"cv_results_{name}.csv", index=False)
        curve = accuracy_vs_k(search, n_features=X_tune.shape[1])
        log.info("%s grid search: %.1f s", name, grid_time)

        rows, metrics_by_k = [], {}
        for row in curve.itertuples():
            timed = fit_and_time(make_pipeline(name, args.seed), row.params, X_fit, y_fit, X_test)
            m = evaluate(y_test, timed.y_pred, labels)
            metrics_by_k[row.k] = m
            rows.append({"test_accuracy": m["accuracy"], "test_macro_f1": m["macro_f1"],
                         "fit_time": timed.fit_time, "predict_time": timed.predict_time})
            log.info("  %s k=%4d cv=%.4f test=%.4f fit=%.2fs predict=%.2fs", name, row.k,
                     row.cv_mean, m["accuracy"], timed.fit_time, timed.predict_time)
        curve = pd.concat([curve, pd.DataFrame(rows)], axis=1)
        curve.insert(0, "classifier", name)
        curve["grid_search_time"] = grid_time

        best = curve.loc[curve["cv_mean"].idxmax()]
        best_models[name] = {
            "k": int(best["k"]),
            "params": {k: (v if isinstance(v, (str, int, float, type(None))) else str(v))
                       for k, v in best["params"].items()},
            "cv_accuracy": float(best["cv_mean"]),
            **metrics_by_k[int(best["k"])],
            "fit_time": float(best["fit_time"]),
            "predict_time": float(best["predict_time"]),
            "tradeoff_k": tradeoff_k(curve, tol=C.TRADEOFF_TOL),
        }
        curves.append(curve)
    return pd.concat(curves, ignore_index=True), best_models


def tradeoff_table(curve: pd.DataFrame, best_models: dict) -> pd.DataFrame:
    rows = []
    for name, g in curve.groupby("classifier", sort=False):
        full = g.loc[g["is_full"]].iloc[0]
        k_star = best_models[name]["tradeoff_k"]
        at_k = g.loc[g["k"] == k_star].iloc[0] if k_star is not None else None
        rows.append({
            "classifier": name,
            "full_cv_accuracy": full["cv_mean"],
            "full_test_accuracy": full["test_accuracy"],
            "full_fit_time": full["fit_time"],
            "tradeoff_k": k_star,
            "cv_accuracy_at_k": None if at_k is None else at_k["cv_mean"],
            "test_accuracy_at_k": None if at_k is None else at_k["test_accuracy"],
            "fit_time_at_k": None if at_k is None else at_k["fit_time"],
            "fit_speedup": None if at_k is None else full["fit_time"] / at_k["fit_time"],
            "best_k": best_models[name]["k"],
            "best_test_accuracy": best_models[name]["accuracy"],
        })
    return pd.DataFrame(rows)


def literature_table(best_models: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {"classifier": n, "this_study_test_accuracy": m["accuracy"], "best_k": m["k"],
         "xiao_2017_test_accuracy": C.LITERATURE_ACCURACY[n],
         "difference_pp": 100 * (m["accuracy"] - C.LITERATURE_ACCURACY[n])}
        for n, m in best_models.items()
    ])


def run_embeddings(args, s, X_train, y_train, out: Path, fig: Path) -> pd.DataFrame:
    X_emb, y_emb = stratified_subset(X_train, y_train, s["embed_per_class"], seed=args.seed + 1)
    embeddings, scores, rows = {}, {}, []
    for method in ("pca", "isomap", "lle"):
        t0 = time.perf_counter()
        Z = embed_2d(method, X_emb, n_neighbors=C.EMBED_NEIGHBORS, seed=args.seed)
        elapsed = time.perf_counter() - t0
        embeddings[method], scores[method] = Z, score_embedding(Z, y_emb, seed=args.seed)
        rows.append({"method": method, **scores[method], "time": elapsed})
        log.info("%s 2D: silhouette=%.3f knn=%.3f (%.1f s)", method,
                 scores[method]["silhouette"], scores[method]["knn_accuracy"], elapsed)
        np.save(out / "cache" / f"embedding_{method}.npy", Z)
    plotting.plot_embeddings(embeddings, y_emb, C.CLASS_NAMES, fig / "embeddings_2d.png", scores)
    table = pd.DataFrame(rows)
    table.to_csv(out / "embeddings.csv", index=False)
    return table


def _rel(path: Path) -> str:
    """Path relative to the repository root when possible (keeps local paths out of results)."""
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except ValueError:
        return Path(path).name


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    s = settings(args)
    out = args.out or ROOT / ("results/quick" if args.quick else "results")
    fig = args.fig or ROOT / ("fig/quick" if args.quick else "fig")
    (out / "cache").mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    X_train, y_train, X_test, y_test = load_fashion_mnist(args.data_dir)
    X_tune, y_tune = stratified_subset(X_train, y_train, s["train_per_class"], seed=args.seed)
    X_fit, y_fit = (X_train, y_train) if args.refit_on == "full" else (X_tune, y_tune)
    log.info("tuning subset %s, final training set %s, test %s", X_tune.shape, X_fit.shape, X_test.shape)

    curve, best_models = run_classifiers(args, s, X_tune, y_tune, X_fit, y_fit, X_test, y_test, out)
    curve.drop(columns=["params"]).assign(params=curve["params"].astype(str)).to_csv(
        out / "accuracy_vs_k.csv", index=False)
    (out / "best_models.json").write_text(json.dumps(best_models, indent=2))
    tradeoff_table(curve, best_models).to_csv(out / "tradeoff.csv", index=False)
    literature_table(best_models).to_csv(out / "literature_comparison.csv", index=False)

    plotting.plot_accuracy_vs_k(curve, fig / "accuracy_vs_k.png")
    plotting.plot_time_vs_k(curve, fig / "time_vs_k.png")
    plotting.plot_confusions({n: np.array(m["confusion"]) for n, m in best_models.items()},
                             C.CLASS_NAMES, fig / "confusion_best.png")
    plotting.plot_per_class_f1({n: m["per_class_f1"] for n, m in best_models.items()},
                               C.CLASS_NAMES, fig / "per_class_f1_best.png")

    if not args.skip_embeddings:
        run_embeddings(args, s, X_train, y_train, out, fig)

    run_info = {**vars(args), **s, "data_dir": None,
                "data_source": "local IDX files" if args.data_dir else "OpenML",
                "out": _rel(out), "fig": _rel(fig),
                "python": platform.python_version(), "sklearn": sklearn.__version__,
                "total_seconds": round(time.perf_counter() - start, 1)}
    (out / "run_info.json").write_text(json.dumps(run_info, indent=2, default=str))
    log.info("done in %.1f s; results in %s, figures in %s", run_info["total_seconds"], _rel(out), _rel(fig))


if __name__ == "__main__":
    main()
