"""Gaussian NB with and without PCA whitening, for every k.

Same tuning subset, folds and var_smoothing grid as run_iteration3.py. For each
(k, whiten) pair the best var_smoothing (by CV) is refit on the tuning subset and
evaluated once on the test set. Writes results/gnb_whitening.csv.

Usage: python scripts/compare_gnb_whitening.py [--data-dir PATH] [--quick]
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fmnist_dr import config as C  # noqa: E402
from fmnist_dr.data import load_fashion_mnist, stratified_subset  # noqa: E402
from fmnist_dr.experiments import accuracy_vs_k, evaluate, fit_and_time, run_grid_search  # noqa: E402
from fmnist_dr.pipelines import make_pipeline  # noqa: E402

log = logging.getLogger("gnb_whitening")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=C.SEED)
    p.add_argument("--out", type=Path)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    per_class, k_grid, folds = (200, [10, 50], 3) if args.quick else (C.TRAIN_PER_CLASS, C.K_GRID, C.CV_FOLDS)
    out = args.out or ROOT / ("results/quick/gnb_whitening.csv" if args.quick else "results/gnb_whitening.csv")
    out.parent.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = load_fashion_mnist(args.data_dir)
    X_tune, y_tune = stratified_subset(X_train, y_train, per_class, seed=args.seed)
    cv = StratifiedKFold(folds, shuffle=True, random_state=args.seed)
    search = run_grid_search("gnb", X_tune, y_tune, k_grid, cv, n_jobs=args.n_jobs,
                             seed=args.seed, whiten=True)
    curve = accuracy_vs_k(search, n_features=X_tune.shape[1], split_by="pca__whiten")

    labels = list(range(len(C.CLASS_NAMES)))
    rows = []
    for row in curve.itertuples():
        timed = fit_and_time(make_pipeline("gnb", args.seed), row.params, X_tune, y_tune, X_test)
        m = evaluate(y_test, timed.y_pred, labels)
        rows.append({"k": row.k, "whiten": row.pca__whiten, "cv_mean": row.cv_mean,
                     "cv_std": row.cv_std, "test_accuracy": m["accuracy"],
                     "test_macro_f1": m["macro_f1"],
                     "var_smoothing": row.params["clf__var_smoothing"]})
        log.info("k=%4d whiten=%-5s cv=%.4f test=%.4f var_smoothing=%g", row.k, row.pca__whiten,
                 row.cv_mean, m["accuracy"], row.params["clf__var_smoothing"])
    pd.DataFrame(rows).to_csv(out, index=False)
    log.info("wrote %s", out.relative_to(ROOT) if out.is_relative_to(ROOT) else out)


if __name__ == "__main__":
    main()
