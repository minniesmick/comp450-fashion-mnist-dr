"""Loading Fashion-MNIST and drawing stratified subsets."""

from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

_IDX_DTYPES = {0x08: np.uint8, 0x09: np.int8, 0x0B: ">i2", 0x0C: ">i4", 0x0D: ">f4", 0x0E: ">f8"}
_FILES = {
    "X_train": "train-images-idx3-ubyte",
    "y_train": "train-labels-idx1-ubyte",
    "X_test": "t10k-images-idx3-ubyte",
    "y_test": "t10k-labels-idx1-ubyte",
}


def read_idx(path: str | Path) -> np.ndarray:
    """Read an IDX file (the format of the official MNIST/Fashion-MNIST files), gzipped or not."""
    path = Path(path)
    raw = path.read_bytes()
    if raw[:2] == b"\x1f\x8b":
        raw = gzip.decompress(raw)
    zero, dtype_code, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype_code not in _IDX_DTYPES:
        raise ValueError(f"Not an IDX file: {path}")
    shape = struct.unpack(">" + "I" * ndim, raw[4 : 4 + 4 * ndim])
    data = np.frombuffer(raw, dtype=_IDX_DTYPES[dtype_code], offset=4 + 4 * ndim)
    return data.reshape(shape)


def _find(data_dir: Path, stem: str) -> Path:
    for candidate in (data_dir / f"{stem}.gz", data_dir / stem):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{stem}(.gz) not found in {data_dir}")


def load_fashion_mnist(
    data_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return X_train, y_train, X_test, y_test with pixels min-max scaled to [0, 1].

    With ``data_dir`` the four official ``*-ubyte.gz`` files are read from that folder.
    Without it the data come from OpenML (``fetch_openml("Fashion-MNIST")``), whose first
    60,000 rows are the official training set and last 10,000 the official test set.
    """
    if data_dir is not None:
        data_dir = Path(data_dir)
        arrays = {key: read_idx(_find(data_dir, stem)) for key, stem in _FILES.items()}
        X_train = arrays["X_train"].reshape(len(arrays["X_train"]), -1)
        X_test = arrays["X_test"].reshape(len(arrays["X_test"]), -1)
        y_train = arrays["y_train"].astype(int)
        y_test = arrays["y_test"].astype(int)
    else:
        from sklearn.datasets import fetch_openml

        X, y = fetch_openml(
            "Fashion-MNIST", version=1, return_X_y=True, as_frame=False, parser="auto"
        )
        y = y.astype(int)
        X_train, y_train, X_test, y_test = X[:60_000], y[:60_000], X[60_000:], y[60_000:]

    scale = np.float32(255.0)
    return (
        np.asarray(X_train, dtype=np.float32) / scale,
        y_train,
        np.asarray(X_test, dtype=np.float32) / scale,
        y_test,
    )


def stratified_subset(
    X: np.ndarray, y: np.ndarray, n_per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n_per_class`` rows from every class without replacement (rows shuffled)."""
    rng = np.random.default_rng(seed)
    picks = []
    for label in np.unique(y):
        idx = np.flatnonzero(y == label)
        if n_per_class > len(idx):
            raise ValueError(
                f"n_per_class={n_per_class} exceeds the {len(idx)} rows of class {label}"
            )
        picks.append(rng.choice(idx, size=n_per_class, replace=False))
    order = rng.permutation(np.concatenate(picks))
    return X[order], y[order]
