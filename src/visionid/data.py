"""Data loading and splitting for VisionID.

Dataset: Olivetti faces (the ORL/AT&T database): 40 people x 10 images, 64x64.
All splits are done by INDEX so the same image can never appear in two sets.
"""
import numpy as np
from sklearn.datasets import fetch_olivetti_faces

SEED = 42


def load_faces():
    """Return images (400, 64, 64) float32 in [0, 1] and labels (400,)."""
    d = fetch_olivetti_faces()
    return d.images.astype(np.float32), d.target.astype(int)


def closed_set_split(y, n_train=6, n_val=2, seed=SEED):
    """Per-person split. With 10 images/person -> 6 train, 2 val, 2 test."""
    rng = np.random.default_rng(seed)
    train, val, test = [], [], []
    for person in np.unique(y):
        idx = rng.permutation(np.where(y == person)[0])
        train += list(idx[:n_train])
        val += list(idx[n_train:n_train + n_val])
        test += list(idx[n_train + n_val:])
    return {
        "train": np.array(train),
        "val": np.array(val),
        "test": np.array(test),
    }


def open_set_split(y, n_unknown=10, n_train=6, n_val=2, seed=SEED):
    """Known people get train/val/test. Unknown people never appear in training.

    Unknown people are divided into two groups:
    - unknown_val : used ONLY to choose the rejection threshold
    - unknown_test: used ONLY for the final evaluation
    """
    rng = np.random.default_rng(seed)
    people = rng.permutation(np.unique(y))
    unknown_people = people[:n_unknown]
    known_people = np.sort(people[n_unknown:])

    half = n_unknown // 2
    unk_val_people = unknown_people[:half]
    unk_test_people = unknown_people[half:]

    known_idx = np.where(np.isin(y, known_people))[0]
    sub = closed_set_split(y[known_idx], n_train, n_val, seed)
    out = {name: known_idx[idx] for name, idx in sub.items()}

    out["unknown_val"] = np.where(np.isin(y, unk_val_people))[0]
    out["unknown_test"] = np.where(np.isin(y, unk_test_people))[0]
    out["known_people"] = known_people
    out["unknown_people"] = np.sort(unknown_people)
    return out


def assert_disjoint(*index_arrays):
    """Raise if any image index appears in more than one set (data leakage)."""
    seen = set()
    for arr in index_arrays:
        s = set(int(i) for i in arr)
        if seen & s:
            raise AssertionError("Data leakage: overlapping indices found")
        seen |= s
