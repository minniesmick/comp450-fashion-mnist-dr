import gzip
import struct

import numpy as np
import pytest

from fmnist_dr.data import load_fashion_mnist, read_idx, stratified_subset


def _write_idx(path, array: np.ndarray) -> None:
    header = struct.pack(">HBB", 0, 0x08, array.ndim)
    header += struct.pack(">" + "I" * array.ndim, *array.shape)
    with gzip.open(path, "wb") as f:
        f.write(header + array.astype(np.uint8).tobytes())


def test_read_idx_round_trip(tmp_path):
    images = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    path = tmp_path / "imgs.gz"
    _write_idx(path, images)
    np.testing.assert_array_equal(read_idx(path), images)


def test_read_idx_rejects_bad_magic(tmp_path):
    path = tmp_path / "bad"
    path.write_bytes(b"\x01\x02\x08\x01" + b"\x00" * 8)
    with pytest.raises(ValueError, match="IDX"):
        read_idx(path)


def test_load_from_local_dir_scales_and_flattens(tmp_path):
    rng = np.random.default_rng(0)
    _write_idx(tmp_path / "train-images-idx3-ubyte.gz", rng.integers(0, 256, (20, 28, 28)))
    _write_idx(tmp_path / "train-labels-idx1-ubyte.gz", np.arange(20) % 10)
    _write_idx(tmp_path / "t10k-images-idx3-ubyte.gz", rng.integers(0, 256, (5, 28, 28)))
    _write_idx(tmp_path / "t10k-labels-idx1-ubyte.gz", np.arange(5))

    X_tr, y_tr, X_te, y_te = load_fashion_mnist(data_dir=tmp_path)

    assert X_tr.shape == (20, 784) and X_te.shape == (5, 784)
    assert X_tr.dtype == np.float32
    assert 0.0 <= X_tr.min() and X_tr.max() <= 1.0
    np.testing.assert_array_equal(y_te, np.arange(5))


def test_load_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_fashion_mnist(data_dir=tmp_path / "nope")


def test_stratified_subset_is_balanced_and_reproducible(toy_data):
    X, y = toy_data
    Xa, ya = stratified_subset(X, y, n_per_class=50, seed=1)
    Xb, yb = stratified_subset(X, y, n_per_class=50, seed=1)
    assert np.bincount(ya).tolist() == [50, 50, 50]
    np.testing.assert_array_equal(Xa, Xb)
    np.testing.assert_array_equal(ya, yb)


def test_stratified_subset_too_large_raises(toy_data):
    X, y = toy_data
    with pytest.raises(ValueError, match="n_per_class"):
        stratified_subset(X, y, n_per_class=10_000, seed=0)
